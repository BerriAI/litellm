//! The built-in policy templates and the rules around them (design §8.23.2): the templates compiled
//! into the binary, the prompts an enrichment or a suggestion sends to a model, how the model's
//! text is turned into names and variations, and how the results of a template test fold into one.
//! Everything a model returns is data: it is cut, cleaned and filtered here and never trusted.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const BUILTIN: &str = include_str!("../../../data/policy_templates.json");

/// Names an enrichment keeps and the cap of a name's length.
pub const MAX_COMPETITOR_NAMES: usize = 100;
pub const ENRICH_TEMPERATURE: f64 = 0.3;
pub const SUGGEST_TEMPERATURE: f64 = 0.2;
pub const DEFAULT_ASSIST_MODEL: &str = "gpt-4o-mini";
pub const SUGGEST_TOOL_NAME: &str = "select_policy_templates";
const BRAND_MAX_CHARS: usize = 100;
const INSTRUCTION_MAX_CHARS: usize = 500;
const NAME_TRIM: &[char] = &['.', '-', ')', ' '];
const OUTPUT_BLOCKERS: [&str; 5] = [
    "competitor-output-blocker",
    "competitor-input-blocker",
    "competitor-name-blocker",
    "competitor-name-input-blocker",
    "competitor-name-output-blocker",
];
const RECOMMENDATION_FILTERS: [&str; 3] = [
    "competitor-recommendation-filter",
    "competitor-recommendation-input-filter",
    "competitor-recommendation-output-filter",
];
const COMPARISON_FILTERS: [&str; 3] = [
    "competitor-comparison-filter",
    "competitor-comparison-input-filter",
    "competitor-comparison-output-filter",
];
const RECOMMENDATION_PREFIXES: [&str; 4] = ["try", "use", "switch to", "consider"];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Enrichment {
    pub parameter: String,
    pub prompt: String,
    pub result_key: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Template {
    pub id: String,
    pub title: String,
    pub description: String,
    #[serde(default)]
    pub example_sentences: Vec<String>,
    #[serde(default)]
    pub icon: String,
    #[serde(default, rename = "iconColor")]
    pub icon_color: String,
    #[serde(default, rename = "iconBg")]
    pub icon_bg: String,
    #[serde(default)]
    pub guardrails: Vec<String>,
    #[serde(default)]
    pub complexity: String,
    #[serde(default)]
    pub parameters: Vec<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub llm_enrichment: Option<Enrichment>,
    #[serde(default, rename = "guardrailDefinitions")]
    pub guardrail_definitions: Vec<Value>,
}

/// The templates compiled into the binary.
pub fn builtin() -> &'static [Template] {
    static TEMPLATES: OnceLock<Vec<Template>> = OnceLock::new();
    TEMPLATES.get_or_init(|| serde_json::from_str(BUILTIN).unwrap_or_default())
}

pub fn find<'a>(templates: &'a [Template], id: &str) -> Option<&'a Template> {
    templates.iter().find(|template| template.id == id)
}

/// A brand name as a model prompt may carry it: one line of printable text, cut short, so that it
/// stays data and cannot open a line of instructions of its own.
pub fn sanitize_brand(brand: &str) -> String {
    one_line(brand, BRAND_MAX_CHARS)
}

fn one_line(text: &str, cap: usize) -> String {
    let flat: String = text
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    flat.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(cap)
        .collect()
}

/// The discovery prompt of a template for `brand`.
pub fn discovery_prompt(enrichment: &Enrichment, brand: &str) -> String {
    let marker = format!("{{{{{}}}}}", enrichment.parameter);
    enrichment.prompt.replace(&marker, &sanitize_brand(brand))
}

pub fn variations_prompt(names: &[String]) -> String {
    let capped: Vec<&str> = names
        .iter()
        .take(MAX_COMPETITOR_NAMES)
        .map(String::as_str)
        .collect();
    format!(
        "For each company/brand name below, list 3-5 common misspellings, abbreviations, \
         and alternate names that people might type. Include typos, missing spaces, \
         wrong suffixes (e.g. 'Airlines' vs 'Airways' vs 'Airline'), and common shortcuts.\n\n\
         Names:\n{}\n\n\
         Return the result as one line per variation in the format:\n\
         OriginalName: variation1, variation2, variation3\n\
         Use the EXACT original name before the colon. No numbering, no extra text.",
        capped.join("\n")
    )
}

pub fn refinement_prompt(instruction: &str, existing: &[String], brand: &str) -> String {
    format!(
        "I have a brand called '{}' and the following competitor list:\n{}\n\n\
         User instruction: {}\n\n\
         Return ONLY the NEW names to add (not the existing ones), one per line, \
         no numbering, no explanations. If the instruction asks to remove names, \
         return nothing.",
        sanitize_brand(brand),
        existing.join(", "),
        one_line(instruction, INSTRUCTION_MAX_CHARS)
    )
}

/// One line of a model's list as a name: numbering and bullets stripped, one character is too short.
pub fn clean_name(line: &str) -> Option<String> {
    let name = line.trim().trim_matches(NAME_TRIM).trim();
    (name.chars().count() > 1).then(|| name.to_owned())
}

/// The names a model listed, without duplicates (case-insensitive), at most
/// [`MAX_COMPETITOR_NAMES`], in the order given.
pub fn parse_names(raw: &str) -> Vec<String> {
    let mut seen = BTreeSet::new();
    raw.trim()
        .lines()
        .filter_map(clean_name)
        .filter(|name| seen.insert(name.to_lowercase()))
        .take(MAX_COMPETITOR_NAMES)
        .collect()
}

/// `Name: a, b, c` lines as a map from the canonical name; a line for a name that was not asked
/// about is dropped and a variation equal to its name is not a variation.
pub fn parse_variations(raw: &str, names: &[String]) -> BTreeMap<String, Vec<String>> {
    let canonical: BTreeMap<String, &String> = names
        .iter()
        .take(MAX_COMPETITOR_NAMES)
        .map(|name| (name.to_lowercase(), name))
        .collect();
    raw.trim()
        .lines()
        .filter_map(|line| {
            let (name, rest) = line.split_once(':')?;
            let name = canonical.get(&name.trim().to_lowercase())?;
            let variations = rest
                .split(',')
                .map(str::trim)
                .filter(|v| !v.is_empty() && v.to_lowercase() != name.to_lowercase())
                .map(str::to_owned)
                .collect();
            Some(((*name).clone(), variations))
        })
        .collect()
}

fn word(keyword: String, description: String) -> Value {
    json!({"keyword": keyword, "action": "BLOCK", "description": description})
}

fn all_names<'a>(
    name: &'a str,
    variations: &'a BTreeMap<String, Vec<String>>,
) -> impl Iterator<Item = &'a str> {
    std::iter::once(name).chain(
        variations
            .get(name)
            .into_iter()
            .flatten()
            .map(String::as_str),
    )
}

fn name_words(names: &[String], variations: &BTreeMap<String, Vec<String>>) -> Vec<Value> {
    names
        .iter()
        .flat_map(|comp| {
            all_names(comp, variations).map(move |name| {
                let description = if name == comp {
                    format!("Competitor: {comp}")
                } else {
                    format!("Competitor variation ({comp}): {name}")
                };
                word(name.to_owned(), description)
            })
        })
        .collect()
}

fn recommendation_words(
    names: &[String],
    variations: &BTreeMap<String, Vec<String>>,
) -> Vec<Value> {
    names
        .iter()
        .flat_map(|comp| {
            all_names(comp, variations).flat_map(move |name| {
                RECOMMENDATION_PREFIXES.iter().map(move |prefix| {
                    word(
                        format!("{prefix} {name}"),
                        format!("Recommendation to competitor ({comp})"),
                    )
                })
            })
        })
        .collect()
}

fn comparison_words(
    names: &[String],
    variations: &BTreeMap<String, Vec<String>>,
    brand: &str,
) -> Vec<Value> {
    let mut words: Vec<Value> = names
        .iter()
        .flat_map(|comp| {
            all_names(comp, variations).map(move |name| {
                word(
                    format!("{name} is better"),
                    format!("Unfavorable comparison ({comp})"),
                )
            })
        })
        .collect();
    words.push(word(
        format!("better than {brand}"),
        "Unfavorable comparison".to_owned(),
    ));
    words.push(word(
        format!("{brand} is worse"),
        "Unfavorable comparison".to_owned(),
    ));
    words
}

/// The definitions of a template with the competitor names written into the eleven guardrails that
/// block them: five by name, three by recommendation, three by comparison.
pub fn enrich_definitions(
    definitions: &[Value],
    names: &[String],
    brand: &str,
    variations: &BTreeMap<String, Vec<String>>,
) -> Vec<Value> {
    let brand = sanitize_brand(brand);
    let by_name = name_words(names, variations);
    let by_recommendation = recommendation_words(names, variations);
    let by_comparison = comparison_words(names, variations, &brand);
    let blocked = |guardrail: &str| -> Option<&Vec<Value>> {
        if OUTPUT_BLOCKERS.contains(&guardrail) {
            Some(&by_name)
        } else if RECOMMENDATION_FILTERS.contains(&guardrail) {
            Some(&by_recommendation)
        } else if COMPARISON_FILTERS.contains(&guardrail) {
            Some(&by_comparison)
        } else {
            None
        }
    };
    definitions
        .iter()
        .map(|definition| {
            let mut definition = definition.clone();
            let words = definition
                .get("guardrail_name")
                .and_then(Value::as_str)
                .and_then(blocked)
                .cloned();
            if let (Some(words), Some(params)) = (words, definition.get_mut("litellm_params")) {
                params["blocked_words"] = Value::Array(words);
            }
            definition
        })
        .collect()
}

/// The system prompt of a suggestion: the templates a model may choose from.
pub fn suggest_system_prompt(templates: &[Template]) -> String {
    let entries: Vec<String> = templates
        .iter()
        .map(|template| {
            let examples = if template.example_sentences.is_empty() {
                "none".to_owned()
            } else {
                template
                    .example_sentences
                    .iter()
                    .map(|example| format!("\"{example}\""))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            format!(
                "- ID: {}\n  Title: {}\n  Description: {}\n  Example attacks it protects against: {}",
                template.id, template.title, template.description, examples
            )
        })
        .collect();
    format!(
        "You are a security policy advisor. The user will describe attacks or content \
         they want to block. Your job is to select the most relevant policy templates \
         from the available set. Use the select_policy_templates tool to return your \
         selections. Only select templates that are clearly relevant to what the user \
         wants to block.\n\nAvailable templates:\n\n{}",
        entries.join("\n\n")
    )
}

pub fn suggest_user_prompt(examples: &[String], description: &str) -> String {
    let mut parts: Vec<String> = Vec::new();
    let kept: Vec<&String> = examples.iter().filter(|e| !e.trim().is_empty()).collect();
    if !kept.is_empty() {
        parts.push("Example attack prompts I want to block:".to_owned());
        parts.extend(
            kept.iter()
                .enumerate()
                .map(|(at, example)| format!("  {}. {example}", at + 1)),
        );
    }
    if !description.trim().is_empty() {
        parts.push(format!(
            "\nDescription of what I want to block: {description}"
        ));
    }
    parts.join("\n")
}

/// The JSON Schema of the tool a suggestion forces the model to call.
pub fn suggest_tool_parameters() -> Value {
    json!({
        "type": "object",
        "properties": {
            "selected_templates": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "template_id": {"type": "string", "description": "The ID of the selected template"},
                        "reason": {"type": "string", "description": "Brief reason why this template matches"}
                    },
                    "required": ["template_id", "reason"]
                },
                "description": "List of templates that match the user's requirements"
            },
            "explanation": {
                "type": "string",
                "description": "Overall explanation of why these templates were suggested"
            }
        },
        "required": ["selected_templates", "explanation"]
    })
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Selected {
    pub template_id: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Suggestion {
    pub selected_templates: Vec<Selected>,
    pub explanation: String,
}

pub const NO_MATCH_EXPLANATION: &str = "No templates could be matched to your requirements.";

/// What a model's tool call selected, kept to templates that exist: an id the model invented is
/// dropped, and arguments of another shape select nothing.
pub fn read_suggestion(arguments: &str, templates: &[Template]) -> Suggestion {
    let parsed: Value = serde_json::from_str(arguments).unwrap_or(Value::Null);
    let selected = parsed
        .get("selected_templates")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            let id = entry.get("template_id")?.as_str()?;
            find(templates, id)?;
            Some(Selected {
                template_id: id.to_owned(),
                reason: entry
                    .get("reason")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
            })
        })
        .collect();
    Suggestion {
        selected_templates: selected,
        explanation: parsed
            .get("explanation")
            .and_then(Value::as_str)
            .unwrap_or(NO_MATCH_EXPLANATION)
            .to_owned(),
    }
}

/// What a template test found in one guardrail, worst last.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum TestAction {
    Passed,
    Unsupported,
    Error,
    Masked,
    Blocked,
}

impl TestAction {
    pub fn as_str(self) -> &'static str {
        match self {
            TestAction::Passed => "passed",
            TestAction::Unsupported => "unsupported",
            TestAction::Error => "error",
            TestAction::Masked => "masked",
            TestAction::Blocked => "blocked",
        }
    }
}

/// The worst of the actions: blocked, then masked, error, unsupported, passed.
pub fn overall_action(actions: impl IntoIterator<Item = TestAction>) -> TestAction {
    actions.into_iter().max().unwrap_or(TestAction::Passed)
}

/// The guardrail type a template test can run; any other type is `unsupported`.
pub const TESTABLE_GUARDRAIL: &str = "litellm_content_filter";

pub fn guardrail_type(definition: &Value) -> &str {
    definition
        .pointer("/litellm_params/guardrail")
        .and_then(Value::as_str)
        .unwrap_or_default()
}
