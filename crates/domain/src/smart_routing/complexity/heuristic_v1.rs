//! The heuristic scorer (§8.24.3): seven built-in dimensions and the operator's own, a weighted
//! sum that is not normalised, mapped to a tier by three boundaries. Only the caller's own words
//! are scored: a system prompt is constant within a session and would saturate the keyword
//! dimensions for every request alike.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use regex::{Regex, RegexBuilder};

use super::DimensionScore;
use super::custom_dims::{self, CompiledDimension};
use super::keywords::{
    DEFAULT_CODE_KEYWORDS, DEFAULT_REASONING_KEYWORDS, DEFAULT_SIMPLE_KEYWORDS,
    DEFAULT_TECHNICAL_KEYWORDS, KeywordMatcher, append_custom,
};
use crate::smart_routing::profile::{
    ComplexityCfg, ComplexityTier, TierBoundaries, TokenThresholds, default_dimension_weights,
};

/// A text this short (in characters per four) is scored as short; see `estimated_tokens`.
const CHARS_PER_TOKEN: usize = 4;
const QUESTION_MARKS_FOR_COMPLEXITY: usize = 3;

static MULTI_STEP: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    [
        (r"first.*?then", true),
        (r"step\s*\d", true),
        (r"\d+\.\s", false),
        (r"[a-z]\)\s", true),
    ]
    .iter()
    .filter_map(|(pattern, insensitive)| {
        RegexBuilder::new(pattern)
            .case_insensitive(*insensitive)
            .build()
            .ok()
    })
    .collect()
});

/// How many multi-step patterns compiled; always four.
pub fn multi_step_pattern_count() -> usize {
    MULTI_STEP.len()
}

/// A keyword dimension's name, signal label, hit thresholds `(low, high)` and scores
/// `(none, low, high)`.
struct KeywordDimension {
    name: &'static str,
    label: &'static str,
    thresholds: (usize, usize),
    scores: (f64, f64, f64),
}

const CODE: KeywordDimension = KeywordDimension {
    name: "codePresence",
    label: "code",
    thresholds: (1, 2),
    scores: (0.0, 0.5, 1.0),
};
const REASONING: KeywordDimension = KeywordDimension {
    name: "reasoningMarkers",
    label: "reasoning",
    thresholds: (1, 2),
    scores: (0.0, 0.7, 1.0),
};
const TECHNICAL: KeywordDimension = KeywordDimension {
    name: "technicalTerms",
    label: "technical",
    thresholds: (2, 4),
    scores: (0.0, 0.5, 1.0),
};
const SIMPLE: KeywordDimension = KeywordDimension {
    name: "simpleIndicators",
    label: "simple",
    thresholds: (1, 2),
    scores: (0.0, -1.0, -1.0),
};

/// The scorer's configuration with every default filled in and every matcher compiled.
#[derive(Debug, Clone)]
pub struct HeuristicCfg {
    code: Vec<KeywordMatcher>,
    reasoning: Vec<KeywordMatcher>,
    technical: Vec<KeywordMatcher>,
    simple: Vec<KeywordMatcher>,
    token_thresholds: TokenThresholds,
    weights: BTreeMap<String, f64>,
    boundaries: TierBoundaries,
    reasoning_override_min_score: f64,
    custom: Vec<CompiledDimension>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Score {
    pub total: f64,
    pub dims: Vec<DimensionScore>,
    pub custom: Vec<(DimensionScore, f64)>,
    pub reasoning_hits: usize,
}

impl Score {
    /// The signals of every dimension that fired, built-in first.
    pub fn signals(&self) -> Vec<String> {
        self.dims
            .iter()
            .chain(self.custom.iter().map(|(dimension, _)| dimension))
            .filter_map(|dimension| dimension.signal.clone())
            .collect()
    }
}

/// The tier a score maps to and whether the reasoning-marker override decided it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Classified {
    pub tier: ComplexityTier,
    pub reasoning_override: bool,
}

fn matchers(
    base: Option<&[String]>,
    defaults: &[&str],
    custom: Option<&[String]>,
) -> Result<Vec<KeywordMatcher>, regex::Error> {
    let base: Vec<String> = match base.filter(|list| !list.is_empty()) {
        Some(list) => list.to_vec(),
        None => defaults
            .iter()
            .map(|keyword| (*keyword).to_owned())
            .collect(),
    };
    append_custom(&base, custom)
        .iter()
        .map(|keyword| KeywordMatcher::new(keyword))
        .collect()
}

impl HeuristicCfg {
    /// The scorer a validated complexity profile describes. Only a keyword that cannot be turned
    /// into a matcher fails, which validation of the profile already refuses.
    pub fn from_profile(cfg: &ComplexityCfg) -> Result<HeuristicCfg, regex::Error> {
        let reasoning_override_min_score = cfg
            .reasoning_override_min_score
            .unwrap_or(cfg.tier_boundaries.simple_medium);
        Ok(HeuristicCfg {
            code: matchers(cfg.code_keywords.as_deref(), DEFAULT_CODE_KEYWORDS, None)?,
            reasoning: matchers(
                cfg.reasoning_keywords.as_deref(),
                DEFAULT_REASONING_KEYWORDS,
                None,
            )?,
            technical: matchers(
                cfg.technical_keywords.as_deref(),
                DEFAULT_TECHNICAL_KEYWORDS,
                cfg.custom_technical_keywords.as_deref(),
            )?,
            simple: matchers(
                cfg.simple_keywords.as_deref(),
                DEFAULT_SIMPLE_KEYWORDS,
                None,
            )?,
            token_thresholds: cfg.token_thresholds,
            weights: cfg.dimension_weights.clone(),
            boundaries: cfg.tier_boundaries.clone(),
            reasoning_override_min_score,
            custom: custom_dims::compile(&cfg.custom_dimensions)?,
        })
    }

    /// The scorer with every default: the one the quality router classifies with.
    pub fn built_in() -> Result<HeuristicCfg, regex::Error> {
        let boundaries = TierBoundaries::default();
        Ok(HeuristicCfg {
            code: matchers(None, DEFAULT_CODE_KEYWORDS, None)?,
            reasoning: matchers(None, DEFAULT_REASONING_KEYWORDS, None)?,
            technical: matchers(None, DEFAULT_TECHNICAL_KEYWORDS, None)?,
            simple: matchers(None, DEFAULT_SIMPLE_KEYWORDS, None)?,
            token_thresholds: TokenThresholds::default(),
            weights: default_dimension_weights(),
            reasoning_override_min_score: boundaries.simple_medium,
            boundaries,
            custom: Vec::new(),
        })
    }

    pub fn boundaries(&self) -> &TierBoundaries {
        &self.boundaries
    }
}

/// Characters over four, the estimate the thresholds are written against.
pub fn estimated_tokens(text: &str) -> usize {
    text.chars().count() / CHARS_PER_TOKEN
}

fn token_dimension(tokens: usize, thresholds: &TokenThresholds) -> DimensionScore {
    let simple = usize::try_from(thresholds.simple).unwrap_or(usize::MAX);
    let complex = usize::try_from(thresholds.complex).unwrap_or(usize::MAX);
    let (score, signal) = if tokens < simple {
        (-1.0, Some(format!("short ({tokens} tokens)")))
    } else if tokens > complex {
        (1.0, Some(format!("long ({tokens} tokens)")))
    } else {
        (0.0, None)
    };
    DimensionScore {
        name: "tokenCount".to_owned(),
        score,
        signal,
    }
}

fn keyword_dimension(
    text: &str,
    keywords: &[KeywordMatcher],
    dimension: &KeywordDimension,
) -> (DimensionScore, usize) {
    let matched: Vec<&str> = keywords
        .iter()
        .filter(|keyword| keyword.matches(text))
        .map(KeywordMatcher::keyword)
        .collect();
    let count = matched.len();
    let (low, high) = dimension.thresholds;
    let (none, below, above) = dimension.scores;
    if count < low {
        return (
            DimensionScore {
                name: dimension.name.to_owned(),
                score: none,
                signal: None,
            },
            count,
        );
    }
    let detail = matched
        .iter()
        .take(3)
        .copied()
        .collect::<Vec<_>>()
        .join(", ");
    let score = if count >= high { above } else { below };
    (
        DimensionScore {
            name: dimension.name.to_owned(),
            score,
            signal: Some(format!("{} ({detail})", dimension.label)),
        },
        count,
    )
}

fn multi_step_dimension(lowered: &str) -> DimensionScore {
    let hit = MULTI_STEP.iter().any(|pattern| pattern.is_match(lowered));
    DimensionScore {
        name: "multiStepPatterns".to_owned(),
        score: if hit { 0.5 } else { 0.0 },
        signal: hit.then(|| "multi-step".to_owned()),
    }
}

fn question_dimension(text: &str) -> DimensionScore {
    let count = text.matches('?').count();
    let complex = count > QUESTION_MARKS_FOR_COMPLEXITY;
    DimensionScore {
        name: "questionComplexity".to_owned(),
        score: if complex { 0.5 } else { 0.0 },
        signal: complex.then(|| format!("{count} questions")),
    }
}

/// Scores `text`, the caller's newest ask.
pub fn score(text: &str, cfg: &HeuristicCfg) -> Score {
    let lowered = text.to_lowercase();
    let (code, _) = keyword_dimension(&lowered, &cfg.code, &CODE);
    let (reasoning, reasoning_hits) = keyword_dimension(&lowered, &cfg.reasoning, &REASONING);
    let (technical, _) = keyword_dimension(&lowered, &cfg.technical, &TECHNICAL);
    let (simple, _) = keyword_dimension(&lowered, &cfg.simple, &SIMPLE);
    let dims = vec![
        token_dimension(estimated_tokens(text), &cfg.token_thresholds),
        code,
        reasoning,
        technical,
        simple,
        multi_step_dimension(&lowered),
        question_dimension(text),
    ];
    let custom = custom_dims::score(&cfg.custom, text);
    let built_in: f64 = dims
        .iter()
        .map(|dimension| dimension.score * cfg.weights.get(&dimension.name).copied().unwrap_or(0.0))
        .sum();
    let own: f64 = custom
        .iter()
        .map(|(dimension, weight)| dimension.score * weight)
        .sum();
    Score {
        total: built_in + own,
        dims,
        custom,
        reasoning_hits,
    }
}

/// The tier a score maps to: strictly below a boundary belongs to the tier under it.
pub fn tier_of(score: f64, boundaries: &TierBoundaries) -> ComplexityTier {
    if score < boundaries.simple_medium {
        ComplexityTier::Simple
    } else if score < boundaries.medium_complex {
        ComplexityTier::Medium
    } else if score < boundaries.complex_reasoning {
        ComplexityTier::Complex
    } else {
        ComplexityTier::Reasoning
    }
}

/// The tier of `text`: two or more reasoning markers promote it to the top tier when the score
/// reaches `reasoning_override_min_score` (the simple/medium boundary when unset), otherwise the
/// boundaries decide.
pub fn classify(text: &str, cfg: &HeuristicCfg) -> (Score, Classified) {
    let scored = score(text, cfg);
    let overridden = scored.reasoning_hits >= 2 && scored.total >= cfg.reasoning_override_min_score;
    let tier = if overridden {
        ComplexityTier::Reasoning
    } else {
        tier_of(scored.total, &cfg.boundaries)
    };
    (
        scored,
        Classified {
            tier,
            reasoning_override: overridden,
        },
    )
}

/// Whether `score` is within `margin` of any of the three boundaries.
pub fn near_boundary(score: f64, boundaries: &TierBoundaries, margin: f64) -> bool {
    [
        boundaries.simple_medium,
        boundaries.medium_complex,
        boundaries.complex_reasoning,
    ]
    .iter()
    .any(|boundary| (score - boundary).abs() <= margin)
}
