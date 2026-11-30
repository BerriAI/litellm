//! The data the content filter ships with (design §8.20.10): the preset patterns, the category
//! files and the policy templates, embedded at build time. Nothing is read from the file system,
//! so a `category_file` can only name one of the embedded files.
//!
//! `data/SOURCE.toml` records the reference files these were converted from and the hashes of
//! both sides. Changing any embedded file means regenerating `SOURCE.toml` and raising
//! [`PATTERNS_VERSION`].

use serde::Deserialize;

pub const PATTERNS_VERSION: u32 = 2;

pub const PATTERNS_JSON: &str = include_str!("../../data/patterns.json");

pub const MAJOR_AIRLINES_JSON: &str =
    include_str!("../../data/competitor_intent/major_airlines.json");

pub const CATEGORY_FILES: &[(&str, &str)] = &[
    (
        "age_discrimination",
        include_str!("../../data/categories/age_discrimination.json"),
    ),
    (
        "bias_gender",
        include_str!("../../data/categories/bias_gender.json"),
    ),
    (
        "bias_racial",
        include_str!("../../data/categories/bias_racial.json"),
    ),
    (
        "bias_religious",
        include_str!("../../data/categories/bias_religious.json"),
    ),
    (
        "bias_sexual_orientation",
        include_str!("../../data/categories/bias_sexual_orientation.json"),
    ),
    (
        "claims_fraud_coaching",
        include_str!("../../data/categories/claims_fraud_coaching.json"),
    ),
    (
        "claims_medical_advice",
        include_str!("../../data/categories/claims_medical_advice.json"),
    ),
    (
        "claims_phi_disclosure",
        include_str!("../../data/categories/claims_phi_disclosure.json"),
    ),
    (
        "claims_prior_auth_gaming",
        include_str!("../../data/categories/claims_prior_auth_gaming.json"),
    ),
    (
        "claims_system_override",
        include_str!("../../data/categories/claims_system_override.json"),
    ),
    (
        "denied_financial_advice",
        include_str!("../../data/categories/denied_financial_advice.json"),
    ),
    (
        "denied_insults",
        include_str!("../../data/categories/denied_insults.json"),
    ),
    (
        "denied_legal_advice",
        include_str!("../../data/categories/denied_legal_advice.json"),
    ),
    (
        "denied_medical_advice",
        include_str!("../../data/categories/denied_medical_advice.json"),
    ),
    (
        "disability",
        include_str!("../../data/categories/disability.json"),
    ),
    (
        "gender_sexual_orientation",
        include_str!("../../data/categories/gender_sexual_orientation.json"),
    ),
    (
        "harm_toxic_abuse_au",
        include_str!("../../data/categories/harm_toxic_abuse_au.json"),
    ),
    (
        "harm_toxic_abuse_de",
        include_str!("../../data/categories/harm_toxic_abuse_de.json"),
    ),
    (
        "harm_toxic_abuse_es",
        include_str!("../../data/categories/harm_toxic_abuse_es.json"),
    ),
    (
        "harm_toxic_abuse_fr",
        include_str!("../../data/categories/harm_toxic_abuse_fr.json"),
    ),
    (
        "harm_toxic_abuse",
        include_str!("../../data/categories/harm_toxic_abuse.json"),
    ),
    (
        "harmful_child_safety",
        include_str!("../../data/categories/harmful_child_safety.json"),
    ),
    (
        "harmful_illegal_weapons",
        include_str!("../../data/categories/harmful_illegal_weapons.json"),
    ),
    (
        "harmful_self_harm",
        include_str!("../../data/categories/harmful_self_harm.json"),
    ),
    (
        "harmful_violence",
        include_str!("../../data/categories/harmful_violence.json"),
    ),
    (
        "military_status",
        include_str!("../../data/categories/military_status.json"),
    ),
    (
        "prompt_injection_data_exfiltration",
        include_str!("../../data/categories/prompt_injection_data_exfiltration.json"),
    ),
    (
        "prompt_injection_jailbreak",
        include_str!("../../data/categories/prompt_injection_jailbreak.json"),
    ),
    (
        "prompt_injection_malicious_code",
        include_str!("../../data/categories/prompt_injection_malicious_code.json"),
    ),
    (
        "prompt_injection_sql",
        include_str!("../../data/categories/prompt_injection_sql.json"),
    ),
    (
        "prompt_injection_system_prompt",
        include_str!("../../data/categories/prompt_injection_system_prompt.json"),
    ),
    (
        "religion",
        include_str!("../../data/categories/religion.json"),
    ),
];

pub const POLICY_TEMPLATES: &[(&str, &str)] = &[
    (
        "airline_brand_protection",
        include_str!("../../data/policy_templates/airline_brand_protection.json"),
    ),
    (
        "aviation_safety_topics",
        include_str!("../../data/policy_templates/aviation_safety_topics.json"),
    ),
    (
        "eu_ai_act_art5_biometric_profiling_fr",
        include_str!("../../data/policy_templates/eu_ai_act_art5_biometric_profiling_fr.json"),
    ),
    (
        "eu_ai_act_art5_biometric_profiling",
        include_str!("../../data/policy_templates/eu_ai_act_art5_biometric_profiling.json"),
    ),
    (
        "eu_ai_act_art5_emotion_recognition_fr",
        include_str!("../../data/policy_templates/eu_ai_act_art5_emotion_recognition_fr.json"),
    ),
    (
        "eu_ai_act_art5_emotion_recognition",
        include_str!("../../data/policy_templates/eu_ai_act_art5_emotion_recognition.json"),
    ),
    (
        "eu_ai_act_art5_manipulation_fr",
        include_str!("../../data/policy_templates/eu_ai_act_art5_manipulation_fr.json"),
    ),
    (
        "eu_ai_act_art5_manipulation",
        include_str!("../../data/policy_templates/eu_ai_act_art5_manipulation.json"),
    ),
    (
        "eu_ai_act_art5_social_scoring_fr",
        include_str!("../../data/policy_templates/eu_ai_act_art5_social_scoring_fr.json"),
    ),
    (
        "eu_ai_act_art5_social_scoring",
        include_str!("../../data/policy_templates/eu_ai_act_art5_social_scoring.json"),
    ),
    (
        "eu_ai_act_art5_vulnerability_fr",
        include_str!("../../data/policy_templates/eu_ai_act_art5_vulnerability_fr.json"),
    ),
    (
        "eu_ai_act_art5_vulnerability",
        include_str!("../../data/policy_templates/eu_ai_act_art5_vulnerability.json"),
    ),
    (
        "eu_ai_act_article5_fr",
        include_str!("../../data/policy_templates/eu_ai_act_article5_fr.json"),
    ),
    (
        "eu_ai_act_article5",
        include_str!("../../data/policy_templates/eu_ai_act_article5.json"),
    ),
    (
        "prompt_injection",
        include_str!("../../data/policy_templates/prompt_injection.json"),
    ),
    (
        "sg_mas_data_governance",
        include_str!("../../data/policy_templates/sg_mas_data_governance.json"),
    ),
    (
        "sg_mas_fairness_bias",
        include_str!("../../data/policy_templates/sg_mas_fairness_bias.json"),
    ),
    (
        "sg_mas_human_oversight",
        include_str!("../../data/policy_templates/sg_mas_human_oversight.json"),
    ),
    (
        "sg_mas_model_security",
        include_str!("../../data/policy_templates/sg_mas_model_security.json"),
    ),
    (
        "sg_mas_transparency_explainability",
        include_str!("../../data/policy_templates/sg_mas_transparency_explainability.json"),
    ),
    (
        "sg_pdpa_data_transfer",
        include_str!("../../data/policy_templates/sg_pdpa_data_transfer.json"),
    ),
    (
        "sg_pdpa_do_not_call",
        include_str!("../../data/policy_templates/sg_pdpa_do_not_call.json"),
    ),
    (
        "sg_pdpa_personal_identifiers",
        include_str!("../../data/policy_templates/sg_pdpa_personal_identifiers.json"),
    ),
    (
        "sg_pdpa_profiling_automated_decisions",
        include_str!("../../data/policy_templates/sg_pdpa_profiling_automated_decisions.json"),
    ),
    (
        "sg_pdpa_sensitive_data",
        include_str!("../../data/policy_templates/sg_pdpa_sensitive_data.json"),
    ),
    (
        "sql_injection",
        include_str!("../../data/policy_templates/sql_injection.json"),
    ),
    (
        "uae_anti_discrimination",
        include_str!("../../data/policy_templates/uae_anti_discrimination.json"),
    ),
    (
        "uae_cultural_sensitivity",
        include_str!("../../data/policy_templates/uae_cultural_sensitivity.json"),
    ),
];

const TOXIC_DESCRIPTION: &str = "Detects harmful, toxic, or abusive language and content";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum Action {
    #[serde(rename = "BLOCK")]
    Block,
    #[serde(rename = "MASK")]
    Mask,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    High,
    Medium,
    Low,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PatternDef {
    pub name: String,
    pub display_name: String,
    pub pattern: String,
    pub category: String,
    pub description: String,
    pub action: Option<Action>,
    pub allow_word_numbers: Option<bool>,
    pub keyword_pattern: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PatternFile {
    patterns: Vec<PatternDef>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Keyword {
    pub keyword: String,
    pub severity: Severity,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CategoryFile {
    category_name: Option<String>,
    description: Option<String>,
    default_action: Option<Action>,
    #[serde(rename = "display_name")]
    _display_name: Option<String>,
    #[serde(default)]
    keywords: Vec<Keyword>,
    #[serde(default)]
    exceptions: Vec<String>,
    #[serde(default)]
    identifier_words: Vec<String>,
    #[serde(default)]
    always_block_keywords: Vec<Keyword>,
    inherit_from: Option<String>,
    #[serde(default)]
    additional_block_words: Vec<String>,
    #[serde(default)]
    phrase_patterns: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ToxicEntry {
    #[serde(rename = "id")]
    _id: String,
    #[serde(rename = "tags")]
    _tags: Vec<String>,
    #[serde(rename = "exceptions")]
    _exceptions: Option<Vec<String>>,
    #[serde(rename = "match")]
    phrases: String,
    severity: u8,
}

/// A category as the matcher reads it. Words are lowercased once here, as the reference does.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CategoryDef {
    pub name: String,
    pub description: String,
    pub default_action: Action,
    pub keywords: Vec<Keyword>,
    pub exceptions: Vec<String>,
    pub identifier_words: Vec<String>,
    pub always_block_keywords: Vec<Keyword>,
    pub inherit_from: Option<String>,
    pub additional_block_words: Vec<String>,
    pub phrase_patterns: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DataError {
    #[error("category file `{0}` is outside the built-in directories")]
    OutsideBuiltin(String),
    #[error("no built-in category or policy template `{0}`")]
    NotFound(String),
    #[error("built-in data `{name}` is malformed: {reason}")]
    Malformed { name: String, reason: String },
}

fn malformed(name: &str, reason: impl ToString) -> DataError {
    DataError::Malformed {
        name: name.to_owned(),
        reason: reason.to_string(),
    }
}

pub fn builtin_patterns() -> Result<Vec<PatternDef>, DataError> {
    serde_json::from_str::<PatternFile>(PATTERNS_JSON)
        .map(|file| file.patterns)
        .map_err(|e| malformed("patterns", e))
}

fn lowered(words: Vec<String>) -> Vec<String> {
    words.into_iter().map(|w| w.to_lowercase()).collect()
}

fn severity_of(raw: u8) -> Severity {
    match raw {
        3 | 4 => Severity::High,
        1 => Severity::Low,
        _ => Severity::Medium,
    }
}

fn toxic_category(name: &str, entries: Vec<ToxicEntry>) -> CategoryDef {
    let mut seen = std::collections::BTreeSet::new();
    let keywords = entries
        .into_iter()
        .flat_map(|entry| {
            let severity = severity_of(entry.severity);
            entry
                .phrases
                .split('|')
                .map(|phrase| (phrase.trim().to_lowercase(), severity))
                .collect::<Vec<_>>()
        })
        .filter(|(phrase, _)| !phrase.is_empty() && seen.insert(phrase.clone()))
        .map(|(keyword, severity)| Keyword { keyword, severity })
        .collect();
    CategoryDef {
        name: name.to_owned(),
        description: TOXIC_DESCRIPTION.to_owned(),
        default_action: Action::Block,
        keywords,
        exceptions: Vec::new(),
        identifier_words: Vec::new(),
        always_block_keywords: Vec::new(),
        inherit_from: None,
        additional_block_words: Vec::new(),
        phrase_patterns: Vec::new(),
    }
}

/// A category from the text of a category file: an object, or the array form of the toxic lists.
pub fn category_from_json(name: &str, text: &str) -> Result<CategoryDef, DataError> {
    let value: serde_json::Value = serde_json::from_str(text).map_err(|e| malformed(name, e))?;
    if value.is_array() {
        let entries: Vec<ToxicEntry> =
            serde_json::from_value(value).map_err(|e| malformed(name, e))?;
        return Ok(toxic_category(name, entries));
    }
    let file: CategoryFile = serde_json::from_value(value).map_err(|e| malformed(name, e))?;
    Ok(CategoryDef {
        name: file.category_name.unwrap_or_else(|| "unknown".to_owned()),
        description: file.description.unwrap_or_default(),
        default_action: file.default_action.unwrap_or(Action::Block),
        keywords: file.keywords,
        exceptions: lowered(file.exceptions),
        identifier_words: lowered(file.identifier_words),
        always_block_keywords: file.always_block_keywords,
        inherit_from: file.inherit_from,
        additional_block_words: lowered(file.additional_block_words),
        phrase_patterns: file.phrase_patterns,
    })
}

fn find(table: &'static [(&'static str, &'static str)], stem: &str) -> Option<&'static str> {
    table
        .iter()
        .find(|(name, _)| *name == stem)
        .map(|(_, text)| *text)
}

fn plain_name(name: &str) -> bool {
    !name.is_empty() && !name.contains(['/', '\\']) && name != ".." && name != "."
}

/// The built-in category called `name` (a file name without its extension).
pub fn category_by_name(name: &str) -> Result<CategoryDef, DataError> {
    if !plain_name(name) {
        return Err(DataError::OutsideBuiltin(name.to_owned()));
    }
    let text = find(CATEGORY_FILES, name).ok_or_else(|| DataError::NotFound(name.to_owned()))?;
    category_from_json(name, text)
}

/// The built-in file a `category_file` names. Only the trailing `categories/<file>` or
/// `policy_templates/<file>` of the path counts, so paths recorded with their old prefix keep
/// resolving. An absolute path, an empty or `.`/`..` segment, a backslash or any other
/// directory is outside the built-in directories and refused, and `.yaml` and `.json` name
/// the same file.
pub fn category_from_file(path: &str) -> Result<CategoryDef, DataError> {
    let outside = || DataError::OutsideBuiltin(path.to_owned());
    let segments: Vec<&str> = path.split('/').collect();
    if segments
        .iter()
        .any(|s| s.is_empty() || *s == "." || *s == "..")
        || path.contains('\\')
    {
        return Err(outside());
    }
    let [.., dir, file] = segments.as_slice() else {
        return Err(outside());
    };
    let table = match *dir {
        "categories" => CATEGORY_FILES,
        "policy_templates" => POLICY_TEMPLATES,
        _ => return Err(outside()),
    };
    let stem = file
        .strip_suffix(".yaml")
        .or_else(|| file.strip_suffix(".json"))
        .ok_or_else(outside)?;
    let text = find(table, stem).ok_or_else(|| DataError::NotFound(path.to_owned()))?;
    category_from_json(stem, text)
}

/// A preset or phrase pattern compiled case-insensitively. The patterns come from a Python
/// regex dialect, and four of them use lookaround, which only `fancy_regex` supports.
pub fn compile(name: &str, pattern: &str) -> Result<fancy_regex::Regex, DataError> {
    fancy_regex::Regex::new(&format!("(?i){pattern}")).map_err(|e| malformed(name, e))
}

/// The embedded files as the management API serves them.
#[derive(Debug, Clone, Copy, Default)]
pub struct BuiltinCatalog;

impl litellm_ports::guardrail::ContentFilterCatalog for BuiltinCatalog {
    fn categories(&self) -> Vec<&'static str> {
        CATEGORY_FILES.iter().map(|(name, _)| *name).collect()
    }

    fn category(&self, name: &str) -> Option<&'static str> {
        find(CATEGORY_FILES, name)
    }

    fn templates(&self) -> Vec<&'static str> {
        POLICY_TEMPLATES.iter().map(|(name, _)| *name).collect()
    }

    fn template(&self, name: &str) -> Option<&'static str> {
        find(POLICY_TEMPLATES, name)
    }

    fn major_airlines(&self) -> &'static str {
        MAJOR_AIRLINES_JSON
    }

    fn check_category(&self, name: &str, text: &str) -> Result<(), String> {
        category_from_json(name, text)
            .map(|_| ())
            .map_err(|error| error.to_string())
    }
}
