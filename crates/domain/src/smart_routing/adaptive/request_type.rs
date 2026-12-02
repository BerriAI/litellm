//! The adaptive router's request types (§8.24.4): a fixed list of case-insensitive patterns over
//! the first 2000 characters of the first user message, tried in order, the first hit decides.

use std::sync::LazyLock;

use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};

const SCAN_CHARS: usize = 2000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestType {
    CodeGeneration,
    CodeUnderstanding,
    TechnicalDesign,
    AnalyticalReasoning,
    Writing,
    FactualLookup,
    General,
}

persisted_names!(RequestType, name, {
    CodeGeneration => "code_generation",
    CodeUnderstanding => "code_understanding",
    TechnicalDesign => "technical_design",
    AnalyticalReasoning => "analytical_reasoning",
    Writing => "writing",
    FactualLookup => "factual_lookup",
    General => "general",
});

const RULES: [(&str, RequestType); 16] = [
    (
        r"\b(write|create|generate|implement|build)\s+(?:a |an |the |me )?(?:python|javascript|typescript|java|rust|go|c\+\+|sql|bash|shell)\b",
        RequestType::CodeGeneration,
    ),
    (
        r"\b(write|create|implement|build)\b(?:\s+\w+){0,4}?\s+(function|class|method|script|program|api|endpoint|microservice)\b",
        RequestType::CodeGeneration,
    ),
    (
        r"\b(explain|describe|understand|walk me through|what does)\b.*\b(code|function|method|class|algorithm|snippet)\b",
        RequestType::CodeUnderstanding,
    ),
    (
        r"\b(debug|fix|why (?:is|does|isn't)|what.s wrong|trace)\b.*\b(error|bug|exception|stacktrace|stack trace|traceback)\b",
        RequestType::CodeUnderstanding,
    ),
    (
        r"\b(review|critique)\s+(?:this |my |the )?(?:code|pr|pull request|diff|patch)\b",
        RequestType::CodeUnderstanding,
    ),
    (
        r"\b(design|architect|plan|architecture)\b.*\b(system|service|api|database|schema|module|microservice)\b",
        RequestType::TechnicalDesign,
    ),
    (
        r"\b(should i (?:use|choose|pick)|tradeoffs? between|compare)\b.*\b(library|framework|language|database|protocol|postgres|postgresql|mongodb|dynamodb|mysql|redis|kafka|sql|nosql)\b",
        RequestType::TechnicalDesign,
    ),
    (
        r"\bhow (?:should|do) i (?:design|structure|organize|model)\b",
        RequestType::TechnicalDesign,
    ),
    (
        r"\b(solve|compute|calculate|prove|derive)\b.*\b(equation|integral|derivative|theorem|proof|problem)\b",
        RequestType::AnalyticalReasoning,
    ),
    (
        r"\b(if .+ then|given .+ find|suppose|assume)\b",
        RequestType::AnalyticalReasoning,
    ),
    (
        r"\b(probability|statistics|combinatorics|optimization problem)\b",
        RequestType::AnalyticalReasoning,
    ),
    (
        r"\b(write|draft|compose|rewrite|edit|proofread|polish)\b.*\b(email|essay|blog|post|article|letter|memo|copy|paragraph|sentence)\b",
        RequestType::Writing,
    ),
    (
        r"\b(make (?:this|it)|help me)\s+(?:more |less )?(?:concise|formal|casual|professional|persuasive)\b",
        RequestType::Writing,
    ),
    (
        r"^\s*(who|what|when|where|which)\s+(?:is|was|were|are)\b",
        RequestType::FactualLookup,
    ),
    (
        r"^\s*(define|definition of|meaning of)\b",
        RequestType::FactualLookup,
    ),
    (
        r"^\s*how (?:do you spell|to spell|many .* are there|tall is)\b",
        RequestType::FactualLookup,
    ),
];

static COMPILED: LazyLock<Vec<(Regex, RequestType)>> = LazyLock::new(|| {
    RULES
        .iter()
        .filter_map(|(pattern, kind)| {
            RegexBuilder::new(pattern)
                .case_insensitive(true)
                .build()
                .ok()
                .map(|regex| (regex, *kind))
        })
        .collect()
});

/// How many of the built-in rules compiled; always the length of the rule list.
pub fn compiled_rule_count() -> usize {
    COMPILED.len()
}

pub const RULE_COUNT: usize = RULES.len();

/// The request type of a prompt: the first matching rule, `General` when none matches or the
/// prompt is blank.
pub fn classify(text: &str) -> RequestType {
    if text.trim().is_empty() {
        return RequestType::General;
    }
    let scanned: String = text.chars().take(SCAN_CHARS).collect();
    COMPILED
        .iter()
        .find(|(regex, _)| regex.is_match(&scanned))
        .map_or(RequestType::General, |(_, kind)| *kind)
}
