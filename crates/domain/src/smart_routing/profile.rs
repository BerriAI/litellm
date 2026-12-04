//! Router profile configuration and its write-time rules (design §8.24.1 to §8.24.5). The field
//! rules of each kind are ported from the reference `config.py` of its router strategy.

use std::collections::{BTreeMap, BTreeSet};

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;

use super::complexity::custom_dims;
use super::text::DEFAULT_MAX_INPUT_CHARS;
use super::tiers::{ReasoningEffort, TierDefinitions, TierTarget};
use super::{ConfigIssue, IssueCode, push};
use crate::admission::models::ModelGroupKind;

const MAX_SEMANTIC_ROUTES: usize = 64;
const MAX_UTTERANCES_PER_ROUTE: usize = 256;
const MAX_CLASSIFICATION_PROMPT_CHARS: usize = 2000;
const MAX_CLASSIFICATION_EXAMPLES_CHARS: usize = 4000;
const MAX_CUSTOM_DIMENSIONS: usize = 16;
const MAX_MATCHERS_PER_DIMENSION: usize = 32;
const MAX_MATCHER_CHARS: usize = 256;
const MAX_MATCHER_CHARS_TOTAL: usize = 4096;
const MAX_DIMENSION_NAME_CHARS: usize = 64;
const MAX_PROFILE_TEXT_CHARS: usize = 4000;
const MAX_SHORT_TEXT_CHARS: usize = 512;
const MAX_CALIBRATION_VERSION_CHARS: usize = 128;
const WEIGHT_SUM_TOLERANCE: f64 = 0.001;
const BUILT_IN_DIMENSIONS: [&str; 7] = [
    "tokenCount",
    "codePresence",
    "reasoningMarkers",
    "technicalTerms",
    "simpleIndicators",
    "multiStepPatterns",
    "questionComplexity",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RouterKind {
    Semantic,
    Complexity,
    Adaptive,
    Quality,
}

persisted_names!(RouterKind, name, {
    Semantic => "semantic",
    Complexity => "complexity",
    Adaptive => "adaptive",
    Quality => "quality",
});

impl Serialize for RouterKind {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.name())
    }
}

impl<'de> Deserialize<'de> for RouterKind {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<RouterKind, D::Error> {
        String::deserialize(deserializer)?
            .parse()
            .map_err(D::Error::custom)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum RouterProfileConfig {
    Semantic(SemanticCfg),
    Complexity(Box<ComplexityCfg>),
    Adaptive(AdaptiveCfg),
    Quality(QualityCfg),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceRole {
    Tier,
    Default,
    Classifier,
    Embedding,
    Compactor,
}

/// A model group a profile points at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reference {
    pub role: ReferenceRole,
    pub name: String,
    pub path: String,
}

/// Answers what kind of group a name resolves to, the way the caller's resolution does.
pub trait GroupKinds {
    fn kind_of(&self, name: &str) -> Option<ModelGroupKind>;
}

/// The profile-level facts the rules cross-check. Without `groups`, references to model groups
/// are not checked (a stored profile is loaded without the write-time view).
pub struct ValidateCtx<'a> {
    pub default_target: Option<&'a str>,
    pub groups: Option<&'a dyn GroupKinds>,
}

impl RouterProfileConfig {
    pub fn kind(&self) -> RouterKind {
        match self {
            RouterProfileConfig::Semantic(_) => RouterKind::Semantic,
            RouterProfileConfig::Complexity(_) => RouterKind::Complexity,
            RouterProfileConfig::Adaptive(_) => RouterKind::Adaptive,
            RouterProfileConfig::Quality(_) => RouterKind::Quality,
        }
    }

    /// Parses the stored `config` document of a profile of `kind`.
    pub fn from_stored(
        kind: RouterKind,
        config: Value,
    ) -> Result<RouterProfileConfig, ConfigIssue> {
        match kind {
            RouterKind::Semantic => parse(config).map(RouterProfileConfig::Semantic),
            RouterKind::Complexity => {
                parse::<ComplexityCfg>(config).map(|c| RouterProfileConfig::Complexity(Box::new(c)))
            }
            RouterKind::Adaptive => parse(config).map(RouterProfileConfig::Adaptive),
            RouterKind::Quality => parse(config).map(RouterProfileConfig::Quality),
        }
    }

    pub fn to_stored(&self) -> Result<Value, serde_json::Error> {
        match self {
            RouterProfileConfig::Semantic(c) => serde_json::to_value(c),
            RouterProfileConfig::Complexity(c) => serde_json::to_value(c),
            RouterProfileConfig::Adaptive(c) => serde_json::to_value(c),
            RouterProfileConfig::Quality(c) => serde_json::to_value(c),
        }
    }

    /// The licensed capabilities the profile uses (§8.17.4 table A, `auto_router`): a complexity
    /// profile that picks the `heuristic_v2`, `capability` or `llm_v2` classifier (or carries the
    /// configuration of one) or customizes its keywords or dimensions. A profile that uses none is
    /// the default and needs no license.
    pub fn licensed_capabilities(&self) -> BTreeSet<&'static str> {
        match self {
            RouterProfileConfig::Complexity(c) => c.licensed_capabilities(),
            RouterProfileConfig::Semantic(_)
            | RouterProfileConfig::Adaptive(_)
            | RouterProfileConfig::Quality(_) => BTreeSet::new(),
        }
    }

    /// Every model group the profile can send a request or a sub-call to.
    pub fn references(&self) -> Vec<Reference> {
        match self {
            RouterProfileConfig::Semantic(c) => c.references(),
            RouterProfileConfig::Complexity(c) => c.references(),
            RouterProfileConfig::Adaptive(c) => {
                names_as_tiers(&c.available_models, "available_models")
            }
            RouterProfileConfig::Quality(c) => {
                names_as_tiers(&c.available_models, "available_models")
            }
        }
    }
}

fn parse<T: for<'de> Deserialize<'de>>(config: Value) -> Result<T, ConfigIssue> {
    serde_path_to_error::deserialize(config).map_err(|error| {
        let message = error.inner().to_string();
        let code = if message.starts_with("unknown field") {
            IssueCode::UnknownField
        } else if message.starts_with("missing field") {
            IssueCode::Missing
        } else {
            IssueCode::Invalid
        };
        ConfigIssue::new(error.path().to_string(), code)
    })
}

fn names_as_tiers(names: &[String], path: &str) -> Vec<Reference> {
    names
        .iter()
        .enumerate()
        .map(|(i, name)| Reference {
            role: ReferenceRole::Tier,
            name: name.clone(),
            path: format!("{path}[{i}]"),
        })
        .collect()
}

/// Checks a profile and reports every broken rule with its path.
pub fn validate(
    config: &RouterProfileConfig,
    ctx: &ValidateCtx<'_>,
) -> Result<(), Vec<ConfigIssue>> {
    let mut issues = Vec::new();
    match config {
        RouterProfileConfig::Semantic(c) => c.validate(ctx, &mut issues),
        RouterProfileConfig::Complexity(c) => c.validate(&mut issues),
        RouterProfileConfig::Adaptive(c) => c.validate(ctx, &mut issues),
        RouterProfileConfig::Quality(c) => c.validate(&mut issues),
    }
    check_references(config, ctx, &mut issues);
    if issues.is_empty() {
        Ok(())
    } else {
        Err(issues)
    }
}

fn check_references(
    config: &RouterProfileConfig,
    ctx: &ValidateCtx<'_>,
    issues: &mut Vec<ConfigIssue>,
) {
    let Some(groups) = ctx.groups else { return };
    let default = ctx
        .default_target
        .filter(|name| !blank(name))
        .map(|name| Reference {
            role: ReferenceRole::Default,
            name: name.to_owned(),
            path: "default_target".to_owned(),
        });
    for reference in config.references().into_iter().chain(default) {
        if blank(&reference.name) {
            continue;
        }
        match groups.kind_of(&reference.name) {
            None => push(issues, reference.path, IssueCode::UnknownGroup),
            Some(ModelGroupKind::SmartRouter) => {
                push(issues, reference.path, IssueCode::NestedRouter)
            }
            Some(_) => {}
        }
    }
}

fn blank(text: &str) -> bool {
    text.trim().is_empty()
}

fn in_range(value: f64, low: f64, high: f64) -> bool {
    value.is_finite() && (low..=high).contains(&value)
}

fn check_range(issues: &mut Vec<ConfigIssue>, path: &str, value: f64, low: f64, high: f64) {
    if !in_range(value, low, high) {
        push(issues, path, IssueCode::OutOfRange);
    }
}

fn check_names(issues: &mut Vec<ConfigIssue>, path: &str, names: &[String]) {
    let mut seen = BTreeSet::new();
    for (i, name) in names.iter().enumerate() {
        if blank(name) {
            push(issues, format!("{path}[{i}]"), IssueCode::Blank);
        } else if !seen.insert(name.as_str()) {
            push(issues, format!("{path}[{i}]"), IssueCode::Duplicate);
        }
    }
}

fn check_not_blank_list(issues: &mut Vec<ConfigIssue>, path: &str, list: Option<&Vec<String>>) {
    for (i, text) in list.into_iter().flatten().enumerate() {
        if blank(text) {
            push(issues, format!("{path}[{i}]"), IssueCode::Blank);
        }
    }
}

fn check_operator_text(issues: &mut Vec<ConfigIssue>, path: &str, text: Option<&str>, cap: usize) {
    let Some(text) = text else { return };
    let stripped = text.trim();
    if stripped.is_empty() {
        push(issues, path, IssueCode::Blank);
    } else if stripped.chars().count() > cap {
        push(issues, path, IssueCode::TooLong);
    }
}

/// The rules of the operator-written classifier sections: neither may be blank or over its cap.
pub fn check_operator_sections(
    prompt: Option<&str>,
    examples: Option<&str>,
    issues: &mut Vec<ConfigIssue>,
) {
    check_operator_text(
        issues,
        "classification_prompt",
        prompt,
        MAX_CLASSIFICATION_PROMPT_CHARS,
    );
    check_operator_text(
        issues,
        "classification_examples",
        examples,
        MAX_CLASSIFICATION_EXAMPLES_CHARS,
    );
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SemanticRoute {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub utterances: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score_threshold: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SemanticCfg {
    pub routes: Vec<SemanticRoute>,
    pub embedding_model: String,
    #[serde(default = "default_max_input_chars")]
    pub max_input_chars: usize,
}

fn default_max_input_chars() -> usize {
    DEFAULT_MAX_INPUT_CHARS
}

impl SemanticCfg {
    fn references(&self) -> Vec<Reference> {
        let routes = self.routes.iter().enumerate().map(|(i, route)| Reference {
            role: ReferenceRole::Tier,
            name: route.name.clone(),
            path: format!("routes[{i}].name"),
        });
        let embedding = Reference {
            role: ReferenceRole::Embedding,
            name: self.embedding_model.clone(),
            path: "embedding_model".to_owned(),
        };
        routes.chain([embedding]).collect()
    }

    fn validate(&self, ctx: &ValidateCtx<'_>, issues: &mut Vec<ConfigIssue>) {
        if self.routes.is_empty() {
            push(issues, "routes", IssueCode::Missing);
        }
        if self.routes.len() > MAX_SEMANTIC_ROUTES {
            push(issues, "routes", IssueCode::TooMany);
        }
        let mut names = BTreeSet::new();
        for (i, route) in self.routes.iter().enumerate() {
            let at = format!("routes[{i}]");
            if blank(&route.name) {
                push(issues, format!("{at}.name"), IssueCode::Blank);
            } else if !names.insert(route.name.as_str()) {
                push(issues, format!("{at}.name"), IssueCode::Duplicate);
            }
            if route.utterances.is_empty() {
                push(issues, format!("{at}.utterances"), IssueCode::Missing);
            }
            if route.utterances.len() > MAX_UTTERANCES_PER_ROUTE {
                push(issues, format!("{at}.utterances"), IssueCode::TooMany);
            }
            check_not_blank_list(issues, &format!("{at}.utterances"), Some(&route.utterances));
            if let Some(threshold) = route.score_threshold {
                check_range(
                    issues,
                    &format!("{at}.score_threshold"),
                    f64::from(threshold),
                    0.0,
                    1.0,
                );
            }
        }
        if blank(&self.embedding_model) {
            push(issues, "embedding_model", IssueCode::Blank);
        }
        if self.max_input_chars == 0 {
            push(issues, "max_input_chars", IssueCode::OutOfRange);
        }
        if ctx.default_target.is_none_or(blank) {
            push(issues, "default_target", IssueCode::Missing);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdaptiveWeights {
    #[serde(default = "default_quality_weight")]
    pub quality: f64,
    #[serde(default = "default_cost_weight")]
    pub cost: f64,
}

fn default_quality_weight() -> f64 {
    0.7
}

fn default_cost_weight() -> f64 {
    0.3
}

impl Default for AdaptiveWeights {
    fn default() -> AdaptiveWeights {
        AdaptiveWeights {
            quality: default_quality_weight(),
            cost: default_cost_weight(),
        }
    }
}

impl AdaptiveWeights {
    fn embedded_default() -> AdaptiveWeights {
        AdaptiveWeights {
            quality: 0.3,
            cost: 0.7,
        }
    }

    fn validate(&self, path: &str, issues: &mut Vec<ConfigIssue>) {
        check_range(issues, &format!("{path}.quality"), self.quality, 0.0, 1.0);
        check_range(issues, &format!("{path}.cost"), self.cost, 0.0, 1.0);
        let sums_to_one = (self.quality + self.cost - 1.0).abs() <= WEIGHT_SUM_TOLERANCE;
        if !sums_to_one {
            push(issues, path, IssueCode::OutOfRange);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdaptiveCfg {
    pub available_models: Vec<String>,
    #[serde(default)]
    pub weights: AdaptiveWeights,
}

impl AdaptiveCfg {
    fn validate(&self, ctx: &ValidateCtx<'_>, issues: &mut Vec<ConfigIssue>) {
        if self.available_models.is_empty() {
            push(issues, "available_models", IssueCode::Missing);
        }
        check_names(issues, "available_models", &self.available_models);
        self.weights.validate("weights", issues);
        if ctx.default_target.is_some() {
            push(issues, "default_target", IssueCode::NotApplicable);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ComplexityTier {
    NonReasoning,
    Simple,
    Medium,
    Complex,
    Reasoning,
}

impl ComplexityTier {
    pub fn name(&self) -> &'static str {
        match self {
            ComplexityTier::NonReasoning => "NON_REASONING",
            ComplexityTier::Simple => "SIMPLE",
            ComplexityTier::Medium => "MEDIUM",
            ComplexityTier::Complex => "COMPLEX",
            ComplexityTier::Reasoning => "REASONING",
        }
    }
}

fn built_in_tiers(non_reasoning: bool) -> Vec<&'static str> {
    let ladder = [
        ComplexityTier::NonReasoning,
        ComplexityTier::Simple,
        ComplexityTier::Medium,
        ComplexityTier::Complex,
        ComplexityTier::Reasoning,
    ];
    ladder
        .iter()
        .filter(|tier| non_reasoning || **tier != ComplexityTier::NonReasoning)
        .map(ComplexityTier::name)
        .collect()
}

fn default_complexity_to_quality() -> BTreeMap<ComplexityTier, u8> {
    BTreeMap::from([
        (ComplexityTier::Simple, 1),
        (ComplexityTier::Medium, 2),
        (ComplexityTier::Complex, 3),
        (ComplexityTier::Reasoning, 4),
    ])
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QualityCfg {
    pub available_models: Vec<String>,
    #[serde(default = "default_complexity_to_quality")]
    pub complexity_to_quality: BTreeMap<ComplexityTier, u8>,
}

impl QualityCfg {
    fn validate(&self, issues: &mut Vec<ConfigIssue>) {
        if self.available_models.is_empty() {
            push(issues, "available_models", IssueCode::Missing);
        }
        check_names(issues, "available_models", &self.available_models);
        for (tier, quality) in &self.complexity_to_quality {
            let at = format!("complexity_to_quality.{}", tier.name());
            if *tier == ComplexityTier::NonReasoning {
                push(issues, &at, IssueCode::UnknownTier);
            }
            if *quality == 0 {
                push(issues, at, IssueCode::OutOfRange);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClassifierType {
    Heuristic,
    HeuristicV2,
    Llm,
    Capability,
    LlmV2,
    Custom,
    HeuristicFirst,
    Hybrid,
    #[serde(alias = "jev")]
    OssClassifier,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalHeuristic {
    Heuristic,
    HeuristicV2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HeuristicV2Artifact {
    Ultrafeedback,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClassifierFallback {
    #[default]
    Heuristic,
    DefaultModel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClassificationMode {
    #[default]
    EveryRequest,
    UserTurn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdaptiveEligible {
    #[default]
    All,
    ClassifiedTier,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClassificationRubric {
    Legacy,
    Agentic,
    Chat,
    Business,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponseFormat {
    #[default]
    JsonSchema,
    JsonObject,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MaxTokensFromTier {
    Off,
    #[default]
    On,
    Clamp,
}

impl Serialize for MaxTokensFromTier {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            MaxTokensFromTier::Off => serializer.serialize_bool(false),
            MaxTokensFromTier::On => serializer.serialize_bool(true),
            MaxTokensFromTier::Clamp => serializer.serialize_str("clamp"),
        }
    }
}

impl<'de> Deserialize<'de> for MaxTokensFromTier {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<MaxTokensFromTier, D::Error> {
        match Value::deserialize(deserializer)? {
            Value::Bool(false) => Ok(MaxTokensFromTier::Off),
            Value::Bool(true) => Ok(MaxTokensFromTier::On),
            Value::String(text) if text == "clamp" => Ok(MaxTokensFromTier::Clamp),
            _ => Err(D::Error::custom("expected true, false or \"clamp\"")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TierBoundaries {
    #[serde(default = "boundary_simple_medium")]
    pub simple_medium: f64,
    #[serde(default = "boundary_medium_complex")]
    pub medium_complex: f64,
    #[serde(default = "boundary_complex_reasoning")]
    pub complex_reasoning: f64,
}

fn boundary_simple_medium() -> f64 {
    0.15
}

fn boundary_medium_complex() -> f64 {
    0.35
}

fn boundary_complex_reasoning() -> f64 {
    0.60
}

impl Default for TierBoundaries {
    fn default() -> TierBoundaries {
        TierBoundaries {
            simple_medium: boundary_simple_medium(),
            medium_complex: boundary_medium_complex(),
            complex_reasoning: boundary_complex_reasoning(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenThresholds {
    #[serde(default = "token_simple")]
    pub simple: u32,
    #[serde(default = "token_complex")]
    pub complex: u32,
}

fn token_simple() -> u32 {
    15
}

fn token_complex() -> u32 {
    400
}

impl Default for TokenThresholds {
    fn default() -> TokenThresholds {
        TokenThresholds {
            simple: token_simple(),
            complex: token_complex(),
        }
    }
}

/// The weights of the heuristic scorer dimensions when a profile names none.
pub fn default_dimension_weights() -> BTreeMap<String, f64> {
    [
        ("tokenCount", 0.10),
        ("codePresence", 0.30),
        ("reasoningMarkers", 0.25),
        ("technicalTerms", 0.25),
        ("simpleIndicators", 0.05),
        ("multiStepPatterns", 0.03),
        ("questionComplexity", 0.02),
    ]
    .into_iter()
    .map(|(name, weight)| (name.to_owned(), weight))
    .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScoringMode {
    Binary,
    MatchCount,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CustomDimension {
    pub name: String,
    pub weight: f64,
    #[serde(default)]
    pub keywords: Vec<String>,
    #[serde(default)]
    pub patterns: Vec<String>,
    #[serde(default = "default_scoring_mode")]
    pub scoring_mode: ScoringMode,
}

fn default_scoring_mode() -> ScoringMode {
    ScoringMode::Binary
}

impl CustomDimension {
    fn validate(&self, at: &str, issues: &mut Vec<ConfigIssue>) {
        let name_ok = !self.name.is_empty()
            && self.name.chars().count() <= MAX_DIMENSION_NAME_CHARS
            && self
                .name
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic())
            && self
                .name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_');
        if !name_ok {
            push(issues, format!("{at}.name"), IssueCode::Invalid);
        }
        if !(self.weight.is_finite() && self.weight > 0.0 && self.weight <= 1.0) {
            push(issues, format!("{at}.weight"), IssueCode::OutOfRange);
        }
        let matchers = self.keywords.iter().chain(&self.patterns);
        if matchers.clone().next().is_none() || matchers.clone().any(|m| blank(m)) {
            push(issues, at, IssueCode::Blank);
        }
        let count = self.keywords.len() + self.patterns.len();
        let chars: usize = matchers.clone().map(|m| m.chars().count()).sum();
        if count > MAX_MATCHERS_PER_DIMENSION || chars > MAX_MATCHER_CHARS_TOTAL {
            push(issues, at, IssueCode::TooMany);
        }
        if matchers
            .clone()
            .any(|m| m.chars().count() > MAX_MATCHER_CHARS)
        {
            push(issues, at, IssueCode::TooLong);
        }
        for (i, pattern) in self.patterns.iter().enumerate() {
            let compiled = regex::RegexBuilder::new(pattern)
                .case_insensitive(true)
                .build();
            if compiled.is_err() {
                push(issues, format!("{at}.patterns[{i}]"), IssueCode::Invalid);
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeywordTierRule {
    pub keywords: Vec<String>,
    pub tier: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReminderMarkerPair {
    pub open: String,
    pub close: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClassifierVisionCfg {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_max_images")]
    pub max_images: u32,
}

fn default_max_images() -> u32 {
    1
}

impl Default for ClassifierVisionCfg {
    fn default() -> ClassifierVisionCfg {
        ClassifierVisionCfg {
            enabled: false,
            max_images: default_max_images(),
        }
    }
}

fn default_classifier_timeout_ms() -> u32 {
    3000
}

/// The default output ceiling of the tier classifier's call, which names one label.
const DEFAULT_CLASSIFIER_MAX_TOKENS: u32 = 256;
/// The largest output ceiling a profile may give the tier classifier.
const MAX_CLASSIFIER_MAX_TOKENS: u32 = 4096;

fn default_classifier_max_tokens() -> u32 {
    DEFAULT_CLASSIFIER_MAX_TOKENS
}

fn default_true() -> bool {
    true
}

fn default_cooldown_seconds() -> f64 {
    30.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClassifierLlmCfg {
    pub model: String,
    /// Output ceiling of the tier classifier call (user ruling 2026-12-03, replaces a constant).
    #[serde(default = "default_classifier_max_tokens")]
    pub max_tokens: u32,
    #[serde(default)]
    pub vision: ClassifierVisionCfg,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
    #[serde(default = "default_classifier_timeout_ms")]
    pub timeout_ms: u32,
    #[serde(default = "default_true")]
    pub circuit_breaker_enabled: bool,
    #[serde(default = "default_cooldown_seconds")]
    pub circuit_breaker_cooldown_seconds: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub classification_rubric: Option<ClassificationRubric>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
}

impl ClassifierLlmCfg {
    fn validate(&self, issues: &mut Vec<ConfigIssue>) {
        let at = "classifier_llm_config";
        if blank(&self.model) {
            push(issues, format!("{at}.model"), IssueCode::Blank);
        }
        if self.vision.max_images == 0 {
            push(
                issues,
                format!("{at}.vision.max_images"),
                IssueCode::OutOfRange,
            );
        }
        if self.timeout_ms == 0 {
            push(issues, format!("{at}.timeout_ms"), IssueCode::OutOfRange);
        }
        if !(1..=MAX_CLASSIFIER_MAX_TOKENS).contains(&self.max_tokens) {
            push(issues, format!("{at}.max_tokens"), IssueCode::OutOfRange);
        }
        if !(self.circuit_breaker_cooldown_seconds.is_finite()
            && self.circuit_breaker_cooldown_seconds > 0.0)
        {
            push(
                issues,
                format!("{at}.circuit_breaker_cooldown_seconds"),
                IssueCode::OutOfRange,
            );
        }
        if self.system_prompt.as_deref().is_some_and(blank) {
            push(issues, format!("{at}.system_prompt"), IssueCode::Blank);
        }
        if self.system_prompt.is_some() && self.classification_rubric.is_some() {
            push(
                issues,
                format!("{at}.classification_rubric"),
                IssueCode::Conflict,
            );
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CapabilityCalibration {
    pub version: String,
    pub slope: f64,
    pub intercept: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CapabilityCfg {
    pub efficient_tier: String,
    pub capable_tier: String,
    pub base_threshold: f64,
    #[serde(default)]
    pub threshold_step: f64,
    #[serde(default = "default_capability_output_tokens")]
    pub max_output_tokens: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration: Option<CapabilityCalibration>,
    #[serde(default)]
    pub response_format: ResponseFormat,
}

fn default_capability_output_tokens() -> u32 {
    4096
}

impl CapabilityCfg {
    fn validate(&self, issues: &mut Vec<ConfigIssue>) {
        let at = "capability_classifier_config";
        for (field, tier) in [
            ("efficient_tier", &self.efficient_tier),
            ("capable_tier", &self.capable_tier),
        ] {
            if blank(tier) {
                push(issues, format!("{at}.{field}"), IssueCode::Blank);
            }
        }
        check_range(
            issues,
            &format!("{at}.base_threshold"),
            self.base_threshold,
            0.0,
            1.0,
        );
        let step_ok = self.threshold_step.is_finite()
            && self.threshold_step >= 0.0
            && self.base_threshold + 2.0 * self.threshold_step <= 1.0;
        if !step_ok {
            push(
                issues,
                format!("{at}.threshold_step"),
                IssueCode::OutOfRange,
            );
        }
        if self.max_output_tokens == 0 {
            push(
                issues,
                format!("{at}.max_output_tokens"),
                IssueCode::OutOfRange,
            );
        }
        if let Some(calibration) = &self.calibration {
            let version = &calibration.version;
            if version.is_empty()
                || version.chars().count() > MAX_CALIBRATION_VERSION_CHARS
                || version != version.trim()
            {
                push(
                    issues,
                    format!("{at}.calibration.version"),
                    IssueCode::Invalid,
                );
            }
            check_range(
                issues,
                &format!("{at}.calibration.slope"),
                calibration.slope,
                0.0,
                20.0,
            );
            check_range(
                issues,
                &format!("{at}.calibration.intercept"),
                calibration.intercept,
                -20.0,
                20.0,
            );
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OssProvider {
    #[serde(alias = "typesafe")]
    Jev,
    Laya,
    Bespoke,
    Databricks,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OssClassifierCfg {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deployment_name: Option<String>,
    #[serde(default = "default_oss_provider")]
    pub provider: OssProvider,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default = "default_classifier_timeout_ms")]
    pub timeout_ms: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    #[serde(default = "default_true")]
    pub circuit_breaker_enabled: bool,
    #[serde(default = "default_cooldown_seconds")]
    pub circuit_breaker_cooldown_seconds: f64,
}

fn default_oss_provider() -> OssProvider {
    OssProvider::Jev
}

impl OssClassifierCfg {
    fn validate(&self, issues: &mut Vec<ConfigIssue>) {
        let at = "opensource_classifier_config";
        if self.timeout_ms == 0 {
            push(issues, format!("{at}.timeout_ms"), IssueCode::OutOfRange);
        }
        if !(self.circuit_breaker_cooldown_seconds.is_finite()
            && self.circuit_breaker_cooldown_seconds > 0.0)
        {
            push(
                issues,
                format!("{at}.circuit_breaker_cooldown_seconds"),
                IssueCode::OutOfRange,
            );
        }
        if self.instructions.as_deref().is_some_and(blank) {
            push(issues, format!("{at}.instructions"), IssueCode::Blank);
        }
        if self.deployment_name.as_deref().is_some_and(blank) {
            push(issues, format!("{at}.deployment_name"), IssueCode::Blank);
        }
        if self.deployment_name.is_some() {
            return;
        }
        let explicit_model = matches!(
            self.provider,
            OssProvider::Laya | OssProvider::Bespoke | OssProvider::Databricks
        );
        match self.model.as_deref() {
            None if explicit_model => push(issues, format!("{at}.model"), IssueCode::Missing),
            Some(model) if blank(model) => push(issues, format!("{at}.model"), IssueCode::Blank),
            Some(model)
                if self.provider == OssProvider::Databricks && !serving_endpoint_name(model) =>
            {
                push(issues, format!("{at}.model"), IssueCode::Invalid)
            }
            _ => {}
        }
    }
}

const DATABRICKS_AI_DECIDE_MODEL: &str = "ai_decide";

fn serving_endpoint_name(model: &str) -> bool {
    let mut chars = model.chars();
    let first_ok = chars
        .next()
        .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
    model == DATABRICKS_AI_DECIDE_MODEL
        || (first_ok && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.')))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LlmV2Calibration {
    pub version: String,
    pub prompt_version: String,
    pub efficient: LlmV2Probability,
    pub capable: LlmV2Probability,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LlmV2Probability {
    pub slope: f64,
    pub intercept: f64,
}

const LLM_V2_PROMPT_VERSION: &str = "llm-v2-1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LlmV2Cfg {
    #[serde(default = "default_v2_efficient_tier")]
    pub efficient_tier: String,
    #[serde(default = "default_v2_capable_tier")]
    pub capable_tier: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub efficient_profile: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capable_profile: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub harness: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub efficient_profile_preset: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capable_profile_preset: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub harness_preset: Option<String>,
    pub max_quality_gap: f64,
    #[serde(default = "default_v2_output_tokens")]
    pub max_output_tokens: u32,
    #[serde(default)]
    pub response_format: ResponseFormat,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration: Option<LlmV2Calibration>,
}

fn default_v2_efficient_tier() -> String {
    ComplexityTier::Simple.name().to_owned()
}

fn default_v2_capable_tier() -> String {
    ComplexityTier::Reasoning.name().to_owned()
}

fn default_v2_output_tokens() -> u32 {
    1024
}

impl LlmV2Cfg {
    fn validate_profiles(&self, issues: &mut Vec<ConfigIssue>) {
        let at = "llm_v2_config";
        for (field, text, preset) in [
            (
                "efficient_profile",
                &self.efficient_profile,
                &self.efficient_profile_preset,
            ),
            (
                "capable_profile",
                &self.capable_profile,
                &self.capable_profile_preset,
            ),
            ("harness", &self.harness, &self.harness_preset),
        ] {
            check_operator_text(
                issues,
                &format!("{at}.{field}"),
                text.as_deref(),
                MAX_PROFILE_TEXT_CHARS,
            );
            if preset.as_deref().is_some_and(blank) {
                push(issues, format!("{at}.{field}_preset"), IssueCode::Blank);
            }
            if text.is_none() && preset.is_none() {
                push(issues, format!("{at}.{field}"), IssueCode::Missing);
            }
        }
        check_range(
            issues,
            &format!("{at}.max_quality_gap"),
            self.max_quality_gap,
            0.0,
            1.0,
        );
        if self.max_output_tokens == 0 {
            push(
                issues,
                format!("{at}.max_output_tokens"),
                IssueCode::OutOfRange,
            );
        }
        if let Some(calibration) = &self.calibration {
            let version = calibration.version.trim();
            if version.is_empty() || version.chars().count() > MAX_SHORT_TEXT_CHARS {
                push(
                    issues,
                    format!("{at}.calibration.version"),
                    IssueCode::Invalid,
                );
            }
            if calibration.prompt_version != LLM_V2_PROMPT_VERSION {
                push(
                    issues,
                    format!("{at}.calibration.prompt_version"),
                    IssueCode::Invalid,
                );
            }
            for (side, p) in [
                ("efficient", calibration.efficient),
                ("capable", calibration.capable),
            ] {
                if !(p.slope.is_finite() && p.slope > 0.0) || !p.intercept.is_finite() {
                    push(
                        issues,
                        format!("{at}.calibration.{side}"),
                        IssueCode::OutOfRange,
                    );
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextCompactionCfg {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default = "default_trigger_ratio")]
    pub trigger_ratio: f64,
    #[serde(default = "default_compaction_max_tokens")]
    pub max_tokens: u32,
    #[serde(default = "default_compaction_timeout_seconds")]
    pub timeout_seconds: f64,
}

fn default_trigger_ratio() -> f64 {
    0.9
}

fn default_compaction_max_tokens() -> u32 {
    4096
}

fn default_compaction_timeout_seconds() -> f64 {
    120.0
}

impl Default for ContextCompactionCfg {
    fn default() -> ContextCompactionCfg {
        ContextCompactionCfg {
            model: None,
            trigger_ratio: default_trigger_ratio(),
            max_tokens: default_compaction_max_tokens(),
            timeout_seconds: default_compaction_timeout_seconds(),
        }
    }
}

fn default_compaction() -> Option<ContextCompactionCfg> {
    Some(ContextCompactionCfg::default())
}

mod compaction_field {
    use serde::de::Error as _;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use serde_json::Value;

    use super::ContextCompactionCfg;

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<ContextCompactionCfg>, D::Error> {
        match Value::deserialize(deserializer)? {
            Value::Null | Value::Bool(false) => Ok(None),
            object @ Value::Object(_) => serde_json::from_value(object)
                .map(Some)
                .map_err(D::Error::custom),
            _ => Err(D::Error::custom("expected false or a compaction object")),
        }
    }

    pub(super) fn serialize<S: Serializer>(
        value: &Option<ContextCompactionCfg>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match value {
            Some(cfg) => cfg.serialize(serializer),
            None => serializer.serialize_bool(false),
        }
    }
}

fn default_tier_distance_penalty() -> f64 {
    0.5
}

/// The number of earlier turns a classifier is shown when a profile sets none.
pub const DEFAULT_CLASSIFIER_CONTEXT_WINDOW_SIZE: u32 = 3;

fn default_classifier_context_window() -> u32 {
    DEFAULT_CLASSIFIER_CONTEXT_WINDOW_SIZE
}

fn default_classifier_context_budget() -> u32 {
    8000
}

fn default_stall_window() -> u32 {
    6
}

fn default_stall_threshold() -> u32 {
    3
}

fn default_window_buffer() -> f64 {
    0.95
}

fn default_match_threshold() -> f64 {
    0.5
}

fn default_cache_aware_output_tokens() -> u32 {
    1024
}

fn default_cache_aware_timeout_ms() -> u64 {
    2000
}

fn default_session_affinity_ttl_seconds() -> u64 {
    3600
}

fn default_heuristic_v2_artifact() -> HeuristicV2Artifact {
    HeuristicV2Artifact::Ultrafeedback
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComplexityCfg {
    pub tiers: BTreeMap<String, TierTarget>,
    #[serde(default)]
    pub enable_non_reasoning_tier: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier_definitions: Option<TierDefinitions>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_tier: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub classification_prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub classification_examples: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tier_labels: BTreeMap<ComplexityTier, String>,
    #[serde(default)]
    pub tier_boundaries: TierBoundaries,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_override_min_score: Option<f64>,
    #[serde(default)]
    pub token_thresholds: TokenThresholds,
    #[serde(default = "default_dimension_weights")]
    pub dimension_weights: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub custom_dimensions: Vec<CustomDimension>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code_keywords: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_keywords: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub technical_keywords: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_technical_keywords: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simple_keywords: Option<Vec<String>>,
    #[serde(default)]
    pub return_raw_model_name: bool,
    #[serde(default = "default_classifier_type")]
    pub classifier_type: ClassifierType,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub llm_v2_config: Option<LlmV2Cfg>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_heuristic: Option<LocalHeuristic>,
    #[serde(default = "default_heuristic_v2_artifact")]
    pub heuristic_v2_artifact: HeuristicV2Artifact,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heuristic_v2_success_threshold: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub classifier_llm_config: Option<ClassifierLlmCfg>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capability_classifier_config: Option<CapabilityCfg>,
    #[serde(
        default,
        alias = "jev_classifier_config",
        skip_serializing_if = "Option::is_none"
    )]
    pub opensource_classifier_config: Option<OssClassifierCfg>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heuristic_first_max_tier: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_boundary_margin: Option<f64>,
    #[serde(default)]
    pub classifier_fallback: ClassifierFallback,
    #[serde(default = "default_classifier_context_window")]
    pub classifier_context_window_size: u32,
    #[serde(default = "default_classifier_context_budget")]
    pub classifier_context_budget_chars: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub classifier_context_per_turn_chars: Option<u32>,
    #[serde(default)]
    pub classifier_context_include_assistant_turns: bool,
    #[serde(default)]
    pub adaptive: bool,
    #[serde(default = "AdaptiveWeights::embedded_default")]
    pub adaptive_weights: AdaptiveWeights,
    #[serde(default = "default_tier_distance_penalty")]
    pub tier_distance_penalty: f64,
    #[serde(default)]
    pub adaptive_eligible: AdaptiveEligible,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub escalation_keywords: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keyword_tier_rules: Option<Vec<KeywordTierRule>>,
    #[serde(default)]
    pub stall_escalation_enabled: bool,
    #[serde(default = "default_stall_window")]
    pub stall_escalation_window: u32,
    #[serde(default = "default_stall_threshold")]
    pub stall_escalation_repeat_threshold: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_mode_min_tier: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_mode_patterns: Option<Vec<String>>,
    #[serde(default)]
    pub max_tokens_from_tier_model: MaxTokensFromTier,
    #[serde(default = "default_true")]
    pub route_housekeeping_to_cheapest_tier: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub housekeeping_patterns: Option<Vec<String>>,
    #[serde(default = "default_compaction", with = "compaction_field")]
    pub context_compaction: Option<ContextCompactionCfg>,
    #[serde(default)]
    pub enable_context_window_escalation: bool,
    #[serde(default = "default_window_buffer")]
    pub context_window_escalation_buffer: f64,
    #[serde(default)]
    pub modality_routing: bool,
    #[serde(default)]
    pub modality_pin_override: bool,
    #[serde(default)]
    pub semantic_keyword_matching: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_model: Option<String>,
    #[serde(default = "default_match_threshold")]
    pub match_threshold: f64,
    #[serde(default)]
    pub classification_mode: ClassificationMode,
    #[serde(default)]
    pub cache_aware_routing: bool,
    #[serde(default = "default_cache_aware_output_tokens")]
    pub cache_aware_routing_output_tokens: u32,
    #[serde(default = "default_cache_aware_timeout_ms")]
    pub cache_aware_routing_timeout_ms: u64,
    #[serde(default)]
    pub session_affinity: bool,
    #[serde(default = "default_true")]
    pub deployment_affinity: bool,
    #[serde(default = "default_session_affinity_ttl_seconds")]
    pub session_affinity_ttl_seconds: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reminder_markers: Option<Vec<ReminderMarkerPair>>,
}

fn default_classifier_type() -> ClassifierType {
    ClassifierType::Heuristic
}

impl ComplexityCfg {
    fn uses_llm_classifier(&self) -> bool {
        matches!(
            self.classifier_type,
            ClassifierType::Llm
                | ClassifierType::Capability
                | ClassifierType::LlmV2
                | ClassifierType::HeuristicFirst
                | ClassifierType::Hybrid
        )
    }

    /// The active tier names in ascending severity: the defined names, or the built-in ladder.
    pub fn tier_names(&self) -> Vec<&str> {
        match &self.tier_definitions {
            Some(definitions) => definitions.names(),
            None => built_in_tiers(self.enable_non_reasoning_tier),
        }
    }

    fn tier_configured(&self, name: &str) -> bool {
        self.tiers
            .get(name)
            .is_some_and(|target| !target.is_empty())
    }

    /// Whether the router will run the `heuristic_v2` classifier: chosen as the classifier, as
    /// the local heuristic of `heuristic_first` or `hybrid`, or configured through its own
    /// knob (the success threshold is read only by it).
    pub fn runs_heuristic_v2(&self) -> bool {
        let local_v2 = matches!(
            self.classifier_type,
            ClassifierType::HeuristicFirst | ClassifierType::Hybrid
        ) && self.local_heuristic == Some(LocalHeuristic::HeuristicV2);
        self.classifier_type == ClassifierType::HeuristicV2
            || local_v2
            || self.heuristic_v2_success_threshold.is_some()
    }

    /// Whether the keywords, weights, boundaries, thresholds, labels, definitions or prompts
    /// differ from the defaults of the heuristic (a customized router, §8.17.4 table A).
    pub fn is_customized(&self) -> bool {
        let keywords = [
            &self.code_keywords,
            &self.reasoning_keywords,
            &self.technical_keywords,
            &self.custom_technical_keywords,
            &self.simple_keywords,
        ];
        !self.custom_dimensions.is_empty()
            || keywords.iter().any(|list| list.is_some())
            || self.dimension_weights != default_dimension_weights()
            || self.tier_boundaries != TierBoundaries::default()
            || self.token_thresholds != TokenThresholds::default()
            || !self.tier_labels.is_empty()
            || self.tier_definitions.is_some()
            || self.classification_prompt.is_some()
            || self.classification_examples.is_some()
            || self.reasoning_override_min_score.is_some()
    }

    /// The licensed capabilities the router will use (§8.17.4 table A, `auto_router`): the
    /// single function the write gate and the runtime ask, so no path to a capability is judged
    /// by a list of its own. A router that uses none is the default and needs no license.
    pub fn licensed_capabilities(&self) -> BTreeSet<&'static str> {
        let mut used = BTreeSet::new();
        if self.runs_heuristic_v2() {
            used.insert("heuristic_v2");
        }
        if self.classifier_type == ClassifierType::Capability
            || self.capability_classifier_config.is_some()
        {
            used.insert("capability");
        }
        if self.classifier_type == ClassifierType::LlmV2 || self.llm_v2_config.is_some() {
            used.insert("llm_v2");
        }
        if self.is_customized() {
            used.insert("customization");
        }
        used
    }

    fn local_heuristic_is_v1(&self) -> bool {
        match self.classifier_type {
            ClassifierType::Heuristic => true,
            ClassifierType::HeuristicFirst | ClassifierType::Hybrid => {
                self.local_heuristic != Some(LocalHeuristic::HeuristicV2)
            }
            _ => false,
        }
    }

    fn references(&self) -> Vec<Reference> {
        let tiers = self.tiers.iter().flat_map(|(tier, target)| {
            target.model_names().into_iter().map(move |name| Reference {
                role: ReferenceRole::Tier,
                name: name.to_owned(),
                path: format!("tiers.{tier}"),
            })
        });
        let classifier = self
            .classifier_llm_config
            .iter()
            .filter(|_| self.uses_llm_classifier())
            .map(|c| {
                (
                    ReferenceRole::Classifier,
                    c.model.as_str(),
                    "classifier_llm_config.model",
                )
            });
        let oss = self
            .opensource_classifier_config
            .iter()
            .filter(|_| self.classifier_type == ClassifierType::OssClassifier)
            .filter_map(|c| c.deployment_name.as_deref())
            .map(|name| {
                (
                    ReferenceRole::Classifier,
                    name,
                    "opensource_classifier_config.deployment_name",
                )
            });
        let compactor = self
            .context_compaction
            .iter()
            .filter_map(|c| c.model.as_deref())
            .map(|name| (ReferenceRole::Compactor, name, "context_compaction.model"));
        let embedding = self
            .embedding_model
            .as_deref()
            .filter(|_| self.semantic_keyword_matching)
            .map(|name| (ReferenceRole::Embedding, name, "embedding_model"));
        let others =
            classifier
                .chain(oss)
                .chain(compactor)
                .chain(embedding)
                .map(|(role, name, path)| Reference {
                    role,
                    name: name.to_owned(),
                    path: path.to_owned(),
                });
        tiers.chain(others).collect()
    }

    fn validate(&self, issues: &mut Vec<ConfigIssue>) {
        self.validate_values(issues);
        self.validate_tier_set(issues);
        self.validate_classifier(issues);
        self.validate_capability_and_v2(issues);
        self.validate_heuristic_gates(issues);
        self.validate_features(issues);
    }

    fn validate_values(&self, issues: &mut Vec<ConfigIssue>) {
        let b = &self.tier_boundaries;
        for (field, value) in [
            ("simple_medium", b.simple_medium),
            ("medium_complex", b.medium_complex),
            ("complex_reasoning", b.complex_reasoning),
        ] {
            check_range(
                issues,
                &format!("tier_boundaries.{field}"),
                value,
                f64::MIN,
                f64::MAX,
            );
        }
        if !(b.simple_medium <= b.medium_complex && b.medium_complex <= b.complex_reasoning) {
            push(issues, "tier_boundaries", IssueCode::OutOfRange);
        }
        if let Some(score) = self.reasoning_override_min_score {
            check_range(
                issues,
                "reasoning_override_min_score",
                score,
                f64::MIN,
                f64::MAX,
            );
        }
        for (name, weight) in &self.dimension_weights {
            let at = format!("dimension_weights.{name}");
            if !BUILT_IN_DIMENSIONS.contains(&name.as_str()) {
                push(issues, &at, IssueCode::UnknownField);
            }
            check_range(issues, &at, *weight, f64::MIN, f64::MAX);
        }
        for (field, list) in [
            ("code_keywords", &self.code_keywords),
            ("reasoning_keywords", &self.reasoning_keywords),
            ("technical_keywords", &self.technical_keywords),
            ("custom_technical_keywords", &self.custom_technical_keywords),
            ("simple_keywords", &self.simple_keywords),
            ("escalation_keywords", &self.escalation_keywords),
            ("plan_mode_patterns", &self.plan_mode_patterns),
            ("housekeeping_patterns", &self.housekeeping_patterns),
        ] {
            check_not_blank_list(issues, field, list.as_ref());
        }
        self.validate_numbers(issues);
    }

    fn validate_numbers(&self, issues: &mut Vec<ConfigIssue>) {
        if let Some(t) = self.heuristic_v2_success_threshold {
            check_range(issues, "heuristic_v2_success_threshold", t, 0.0, 1.0);
        }
        if let Some(m) = self.hybrid_boundary_margin {
            check_range(issues, "hybrid_boundary_margin", m, 0.0, 1.0);
        }
        if !(self.tier_distance_penalty.is_finite() && self.tier_distance_penalty >= 0.0) {
            push(issues, "tier_distance_penalty", IssueCode::OutOfRange);
        }
        self.adaptive_weights.validate("adaptive_weights", issues);
        if self.classifier_context_per_turn_chars == Some(0) {
            push(
                issues,
                "classifier_context_per_turn_chars",
                IssueCode::OutOfRange,
            );
        }
        if self.stall_escalation_window == 0 {
            push(issues, "stall_escalation_window", IssueCode::OutOfRange);
        }
        if self.stall_escalation_repeat_threshold < 2 {
            push(
                issues,
                "stall_escalation_repeat_threshold",
                IssueCode::OutOfRange,
            );
        }
        let buffer = self.context_window_escalation_buffer;
        if !(buffer.is_finite() && buffer > 0.0 && buffer <= 1.0) {
            push(
                issues,
                "context_window_escalation_buffer",
                IssueCode::OutOfRange,
            );
        }
        check_range(issues, "match_threshold", self.match_threshold, 0.0, 1.0);
        if self.cache_aware_routing_timeout_ms == 0 {
            push(
                issues,
                "cache_aware_routing_timeout_ms",
                IssueCode::OutOfRange,
            );
        }
        if self.session_affinity_ttl_seconds == 0 {
            push(
                issues,
                "session_affinity_ttl_seconds",
                IssueCode::OutOfRange,
            );
        }
        if let Some(compaction) = &self.context_compaction {
            validate_compaction(compaction, issues);
        }
        for (i, pair) in self.reminder_markers.iter().flatten().enumerate() {
            let (open, close) = (
                pair.open.trim().to_lowercase(),
                pair.close.trim().to_lowercase(),
            );
            if open.is_empty() || close.is_empty() || open == close {
                push(issues, format!("reminder_markers[{i}]"), IssueCode::Invalid);
            }
        }
        if self.reminder_markers.as_ref().is_some_and(Vec::is_empty) {
            push(issues, "reminder_markers", IssueCode::Missing);
        }
    }

    fn validate_tier_set(&self, issues: &mut Vec<ConfigIssue>) {
        if self.tiers.is_empty() {
            push(issues, "tiers", IssueCode::Missing);
        }
        for (tier, target) in &self.tiers {
            target.validate(&format!("tiers.{tier}"), issues);
        }
        if self.fallback_tier.as_deref().is_some_and(blank) {
            push(issues, "fallback_tier", IssueCode::Blank);
        }
        check_operator_sections(
            self.classification_prompt.as_deref(),
            self.classification_examples.as_deref(),
            issues,
        );
        let names = self.tier_names();
        let unknown_keys = self
            .tiers
            .keys()
            .filter(|key| !names.contains(&key.as_str()));
        for key in unknown_keys {
            push(issues, format!("tiers.{key}"), IssueCode::UnknownTier);
        }
        match &self.tier_definitions {
            None => self.validate_built_in_tiers(issues),
            Some(definitions) => self.validate_defined_tiers(definitions, issues),
        }
        self.validate_non_reasoning(issues);
        self.validate_keyword_rules(&names, issues);
        self.validate_tier_labels(issues);
        self.validate_plan_mode_tier(&names, issues);
    }

    fn validate_built_in_tiers(&self, issues: &mut Vec<ConfigIssue>) {
        if self.fallback_tier.is_some() {
            push(issues, "fallback_tier", IssueCode::NotApplicable);
        }
        self.validate_prompt_conflicts(issues);
    }

    fn validate_prompt_conflicts(&self, issues: &mut Vec<ConfigIssue>) {
        let system_prompt = self
            .classifier_llm_config
            .as_ref()
            .is_some_and(|c| c.system_prompt.is_some());
        for (field, value) in [
            ("classification_prompt", &self.classification_prompt),
            ("classification_examples", &self.classification_examples),
        ] {
            if value.is_none() {
                continue;
            }
            if system_prompt {
                push(issues, field, IssueCode::Conflict);
            } else if !self.uses_llm_classifier() {
                push(issues, field, IssueCode::NotApplicable);
            }
        }
    }

    fn validate_defined_tiers(&self, definitions: &TierDefinitions, issues: &mut Vec<ConfigIssue>) {
        issues.extend(definitions.validate("tier_definitions"));
        if !matches!(
            self.classifier_type,
            ClassifierType::Llm | ClassifierType::OssClassifier | ClassifierType::Custom
        ) {
            push(issues, "classifier_type", IssueCode::Conflict);
        }
        self.validate_tier_definition_conflicts(issues);
        let names = definitions.names();
        for name in &names {
            if !self.tier_configured(name) {
                push(issues, format!("tiers.{name}"), IssueCode::TierUnconfigured);
            }
        }
        match self.fallback_tier.as_deref() {
            Some(tier) if !names.contains(&tier) => {
                push(issues, "fallback_tier", IssueCode::UnknownTier)
            }
            Some(_) => {}
            None => push(issues, "fallback_tier", IssueCode::Missing),
        }
    }

    fn validate_tier_definition_conflicts(&self, issues: &mut Vec<ConfigIssue>) {
        let order_dependent = [
            ("adaptive", self.adaptive),
            ("session_affinity", self.session_affinity),
            (
                "escalation_keywords",
                self.escalation_keywords
                    .as_ref()
                    .is_some_and(|k| !k.is_empty()),
            ),
            ("stall_escalation_enabled", self.stall_escalation_enabled),
        ];
        for (field, enabled) in order_dependent {
            if enabled {
                push(issues, field, IssueCode::Conflict);
            }
        }
        if let Some(llm) = &self.classifier_llm_config {
            if llm.system_prompt.is_some() {
                push(
                    issues,
                    "classifier_llm_config.system_prompt",
                    IssueCode::Conflict,
                );
            }
            if llm.classification_rubric.is_some() {
                push(
                    issues,
                    "classifier_llm_config.classification_rubric",
                    IssueCode::Conflict,
                );
            }
        }
        if self.classifier_fallback == ClassifierFallback::DefaultModel {
            push(issues, "classifier_fallback", IssueCode::Conflict);
        }
        if !self.tier_labels.is_empty() {
            push(issues, "tier_labels", IssueCode::Conflict);
        }
    }

    fn validate_non_reasoning(&self, issues: &mut Vec<ConfigIssue>) {
        if !self.enable_non_reasoning_tier {
            return;
        }
        if self.tier_definitions.is_some() {
            push(issues, "enable_non_reasoning_tier", IssueCode::Conflict);
            return;
        }
        if !matches!(
            self.classifier_type,
            ClassifierType::Llm | ClassifierType::Custom | ClassifierType::OssClassifier
        ) {
            push(issues, "classifier_type", IssueCode::Conflict);
        }
        if !self.tier_configured(ComplexityTier::NonReasoning.name()) {
            push(issues, "tiers.NON_REASONING", IssueCode::TierUnconfigured);
        }
    }

    fn validate_keyword_rules(&self, names: &[&str], issues: &mut Vec<ConfigIssue>) {
        for (i, rule) in self.keyword_tier_rules.iter().flatten().enumerate() {
            let at = format!("keyword_tier_rules[{i}]");
            if rule.keywords.is_empty() || rule.keywords.iter().any(|k| blank(k)) {
                push(issues, format!("{at}.keywords"), IssueCode::Blank);
            }
            if !names.contains(&rule.tier.trim()) {
                push(issues, format!("{at}.tier"), IssueCode::UnknownTier);
            }
        }
    }

    fn validate_tier_labels(&self, issues: &mut Vec<ConfigIssue>) {
        check_tier_labels(&self.tier_labels, self.enable_non_reasoning_tier, issues);
    }

    fn validate_plan_mode_tier(&self, names: &[&str], issues: &mut Vec<ConfigIssue>) {
        let Some(tier) = self.plan_mode_min_tier.as_deref() else {
            return;
        };
        if !names.contains(&tier.trim()) {
            push(issues, "plan_mode_min_tier", IssueCode::UnknownTier);
        } else if !self.tiers.contains_key(tier.trim()) {
            push(issues, "plan_mode_min_tier", IssueCode::TierUnconfigured);
        }
    }

    fn validate_classifier(&self, issues: &mut Vec<ConfigIssue>) {
        if self.classifier_type == ClassifierType::Custom {
            push(issues, "classifier_type", IssueCode::Unsupported);
        }
        match &self.classifier_llm_config {
            Some(llm) => llm.validate(issues),
            None if self.uses_llm_classifier() => {
                push(issues, "classifier_llm_config", IssueCode::Missing)
            }
            None => {}
        }
        match (&self.opensource_classifier_config, self.classifier_type) {
            (Some(oss), ClassifierType::OssClassifier) => oss.validate(issues),
            (Some(_), _) => push(
                issues,
                "opensource_classifier_config",
                IssueCode::NotApplicable,
            ),
            (None, ClassifierType::OssClassifier) => {
                push(issues, "opensource_classifier_config", IssueCode::Missing)
            }
            (None, _) => {}
        }
        if self.hybrid_boundary_margin.is_some() && self.classifier_type != ClassifierType::Hybrid {
            push(issues, "hybrid_boundary_margin", IssueCode::NotApplicable);
        }
        if self.classifier_type == ClassifierType::Hybrid && self.hybrid_boundary_margin.is_none() {
            push(issues, "hybrid_boundary_margin", IssueCode::Missing);
        }
        if self.local_heuristic.is_some()
            && !matches!(
                self.classifier_type,
                ClassifierType::HeuristicFirst | ClassifierType::Hybrid
            )
        {
            push(issues, "local_heuristic", IssueCode::NotApplicable);
        }
        self.validate_heuristic_first(issues);
    }

    fn validate_heuristic_first(&self, issues: &mut Vec<ConfigIssue>) {
        let at = "heuristic_first_max_tier";
        let tier = self.heuristic_first_max_tier.as_deref().map(str::trim);
        if self.classifier_type != ClassifierType::HeuristicFirst {
            if tier.is_some() {
                push(issues, at, IssueCode::NotApplicable);
            }
            return;
        }
        let Some(tier) = tier else {
            push(issues, at, IssueCode::Missing);
            return;
        };
        let names = self.tier_names();
        if !names.contains(&tier) {
            push(issues, at, IssueCode::UnknownTier);
        } else if names.last() == Some(&tier) {
            push(issues, at, IssueCode::OutOfRange);
        } else if !self.tiers.contains_key(tier) {
            push(issues, at, IssueCode::TierUnconfigured);
        }
    }

    fn validate_capability_and_v2(&self, issues: &mut Vec<ConfigIssue>) {
        self.validate_capability(issues);
        self.validate_llm_v2(issues);
    }

    fn validate_capability(&self, issues: &mut Vec<ConfigIssue>) {
        let at = "capability_classifier_config";
        let capability = self.classifier_type == ClassifierType::Capability;
        let Some(cfg) = &self.capability_classifier_config else {
            if capability {
                push(issues, at, IssueCode::Missing);
            }
            return;
        };
        if !capability {
            push(issues, at, IssueCode::NotApplicable);
            return;
        }
        cfg.validate(issues);
        if self.tier_definitions.is_some() {
            push(issues, "tier_definitions", IssueCode::Conflict);
        }
        let names = self.tier_names();
        let mut known = true;
        for (field, tier) in [
            ("efficient_tier", &cfg.efficient_tier),
            ("capable_tier", &cfg.capable_tier),
        ] {
            let tier = tier.trim();
            if !names.contains(&tier) {
                known = false;
                push(issues, format!("{at}.{field}"), IssueCode::UnknownTier);
            } else if !self.tier_configured(tier) {
                push(issues, format!("{at}.{field}"), IssueCode::TierUnconfigured);
            }
        }
        let position = |tier: &str| names.iter().position(|name| *name == tier.trim());
        if known && position(&cfg.capable_tier) <= position(&cfg.efficient_tier) {
            push(issues, format!("{at}.capable_tier"), IssueCode::OutOfRange);
        }
        if self
            .classifier_llm_config
            .as_ref()
            .is_some_and(|c| c.system_prompt.is_some() || c.classification_rubric.is_some())
        {
            push(issues, "classifier_llm_config", IssueCode::NotApplicable);
        }
        for (field, value) in [
            ("classification_prompt", &self.classification_prompt),
            ("classification_examples", &self.classification_examples),
        ] {
            if value.is_some() {
                push(issues, field, IssueCode::NotApplicable);
            }
        }
        if self.classifier_fallback != ClassifierFallback::Heuristic {
            push(issues, "classifier_fallback", IssueCode::Conflict);
        }
    }

    fn validate_llm_v2(&self, issues: &mut Vec<ConfigIssue>) {
        let at = "llm_v2_config";
        let v2_type = self.classifier_type == ClassifierType::LlmV2;
        let Some(cfg) = &self.llm_v2_config else {
            if v2_type {
                push(issues, at, IssueCode::Missing);
            }
            return;
        };
        if !v2_type {
            push(issues, at, IssueCode::NotApplicable);
            return;
        }
        cfg.validate_profiles(issues);
        if self.classifier_fallback != ClassifierFallback::Heuristic {
            push(issues, "classifier_fallback", IssueCode::Conflict);
        }
        if self.adaptive || self.tier_definitions.is_some() || self.enable_non_reasoning_tier {
            push(issues, at, IssueCode::Conflict);
        }
        let has_prompt = self.classification_prompt.is_some()
            || self.classification_examples.is_some()
            || self
                .classifier_llm_config
                .as_ref()
                .is_some_and(|c| c.system_prompt.is_some() || c.classification_rubric.is_some());
        if has_prompt {
            push(issues, at, IssueCode::Conflict);
        }
        let names = built_in_tiers(self.enable_non_reasoning_tier);
        let position = |tier: &str| names.iter().position(|name| *name == tier);
        let (efficient, capable) = (position(&cfg.efficient_tier), position(&cfg.capable_tier));
        for (field, found) in [("efficient_tier", efficient), ("capable_tier", capable)] {
            if found.is_none() {
                push(issues, format!("{at}.{field}"), IssueCode::UnknownTier);
            }
        }
        if let (Some(efficient), Some(capable)) = (efficient, capable)
            && efficient >= capable
        {
            push(
                issues,
                format!("{at}.efficient_tier"),
                IssueCode::OutOfRange,
            );
        }
        self.validate_v2_pools(cfg, issues);
    }

    fn validate_v2_pools(&self, cfg: &LlmV2Cfg, issues: &mut Vec<ConfigIssue>) {
        let configured: BTreeSet<&str> = self
            .tiers
            .iter()
            .filter(|(_, target)| !target.is_empty())
            .map(|(tier, _)| tier.as_str())
            .collect();
        let wanted = BTreeSet::from([cfg.efficient_tier.as_str(), cfg.capable_tier.as_str()]);
        if configured != wanted {
            push(issues, "tiers", IssueCode::Conflict);
            return;
        }
        let pools: Vec<Vec<&str>> = [&cfg.efficient_tier, &cfg.capable_tier]
            .into_iter()
            .map(|tier| {
                self.tiers
                    .get(tier.as_str())
                    .map(TierTarget::model_names)
                    .unwrap_or_default()
            })
            .collect();
        let single_distinct = pools
            .iter()
            .all(|pool| matches!(pool.as_slice(), [only] if !blank(only)))
            && pools.first() != pools.get(1);
        if !single_distinct {
            push(issues, "tiers", IssueCode::Conflict);
        }
    }

    fn validate_heuristic_gates(&self, issues: &mut Vec<ConfigIssue>) {
        if self.custom_dimensions.is_empty() {
            return;
        }
        if self.custom_dimensions.len() > MAX_CUSTOM_DIMENSIONS {
            push(issues, "custom_dimensions", IssueCode::TooMany);
        }
        if !self.local_heuristic_is_v1() {
            push(issues, "custom_dimensions", IssueCode::Conflict);
        }
        let mut names = BTreeSet::new();
        for (i, dimension) in self.custom_dimensions.iter().enumerate() {
            let at = format!("custom_dimensions[{i}]");
            dimension.validate(&at, issues);
            let folded = dimension.name.to_lowercase();
            let shadows = BUILT_IN_DIMENSIONS
                .iter()
                .any(|d| d.to_lowercase() == folded);
            if shadows || !names.insert(folded) {
                push(issues, format!("{at}.name"), IssueCode::Duplicate);
            }
        }
        match custom_dims::validate(&self.custom_dimensions) {
            Ok(()) => {}
            // A pattern that does not compile is reported by `CustomDimension::validate`.
            Err(custom_dims::DimIssue::Pattern {
                refusal: custom_dims::Refusal::Invalid,
                ..
            }) => {}
            Err(custom_dims::DimIssue::Pattern {
                dimension, pattern, ..
            }) => push(
                issues,
                format!("custom_dimensions[{dimension}].patterns[{pattern}]"),
                IssueCode::OutOfRange,
            ),
            Err(custom_dims::DimIssue::TotalWork { .. }) => {
                push(issues, "custom_dimensions", IssueCode::TooMany);
            }
        }
    }

    fn validate_features(&self, issues: &mut Vec<ConfigIssue>) {
        if self.adaptive && self.tiers.values().all(TierTarget::is_empty) {
            push(issues, "adaptive", IssueCode::Missing);
        }
        if self.adaptive {
            for tier in self
                .tiers
                .iter()
                .filter(|(_, target)| target.is_empty())
                .map(|(tier, _)| tier)
            {
                push(issues, format!("tiers.{tier}"), IssueCode::TierUnconfigured);
            }
        }
        if self.semantic_keyword_matching {
            if self.embedding_model.as_deref().is_none_or(blank) {
                push(issues, "embedding_model", IssueCode::Missing);
            }
            if self.keyword_tier_rules.as_ref().is_none_or(Vec::is_empty) {
                push(issues, "keyword_tier_rules", IssueCode::Missing);
            }
        }
        if self.stall_escalation_enabled {
            if self.session_affinity || self.classification_mode == ClassificationMode::UserTurn {
                push(issues, "stall_escalation_enabled", IssueCode::Conflict);
            }
            if self.stall_escalation_repeat_threshold > self.stall_escalation_window {
                push(
                    issues,
                    "stall_escalation_repeat_threshold",
                    IssueCode::OutOfRange,
                );
            }
        }
    }
}

fn validate_compaction(cfg: &ContextCompactionCfg, issues: &mut Vec<ConfigIssue>) {
    let at = "context_compaction";
    if cfg.model.as_deref().is_some_and(blank) {
        push(issues, format!("{at}.model"), IssueCode::Blank);
    }
    if !(cfg.trigger_ratio.is_finite() && cfg.trigger_ratio > 0.0 && cfg.trigger_ratio < 1.0) {
        push(issues, format!("{at}.trigger_ratio"), IssueCode::OutOfRange);
    }
    if cfg.max_tokens < 512 {
        push(issues, format!("{at}.max_tokens"), IssueCode::OutOfRange);
    }
    if !(cfg.timeout_seconds.is_finite() && cfg.timeout_seconds > 0.0) {
        push(
            issues,
            format!("{at}.timeout_seconds"),
            IssueCode::OutOfRange,
        );
    }
}

fn label_in<'a>(labels: &'a BTreeMap<ComplexityTier, String>, canonical: &'a str) -> &'a str {
    labels
        .iter()
        .find(|(tier, _)| tier.name() == canonical)
        .map(|(_, label)| label.trim())
        .filter(|label| !label.is_empty())
        .unwrap_or(canonical)
}

/// The rules of a `tier_labels` map: no blank label, no label that is another built-in tier's
/// name, and no two shown names alike. The one owner of these rules, for a profile and for the
/// classifier prompt preview.
pub fn check_tier_labels(
    labels: &BTreeMap<ComplexityTier, String>,
    enable_non_reasoning_tier: bool,
    issues: &mut Vec<ConfigIssue>,
) {
    for (tier, label) in labels {
        let at = format!("tier_labels.{}", tier.name());
        let stripped = label.trim();
        if stripped.is_empty() {
            push(issues, &at, IssueCode::Blank);
        } else if stripped.to_uppercase() != tier.name()
            && built_in_tiers(true).contains(&stripped.to_uppercase().as_str())
        {
            push(issues, &at, IssueCode::Conflict);
        }
    }
    let shown: Vec<String> = built_in_tiers(enable_non_reasoning_tier)
        .into_iter()
        .map(|canonical| label_in(labels, canonical).to_lowercase())
        .collect();
    let distinct: BTreeSet<&String> = shown.iter().collect();
    if !labels.is_empty() && distinct.len() != shown.len() {
        push(issues, "tier_labels", IssueCode::Duplicate);
    }
}
