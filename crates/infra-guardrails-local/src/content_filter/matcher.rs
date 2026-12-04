//! The matching engine of the content filter (design §8.20.10): preset and custom patterns,
//! category keywords and blocked words, each with a BLOCK or MASK action and a severity
//! threshold. One text goes in, a BLOCK verdict or the text with every MASK applied comes out.
//!
//! The order of the checks, which keyword wins and what a mask leaves behind follow the reference
//! implementation. A configuration the reference would skip with a log line (an unknown preset, a
//! bad category name, a file outside the built-in directories) is refused here instead.

use std::collections::{HashMap, HashSet};

use fancy_regex::Regex as FancyRegex;
use regex::{NoExpand, Regex};
use serde::Deserialize;

use super::competitor::CompetitorSpec;
use super::data::{
    Action, CategoryDef, DataError, PatternDef, Severity, builtin_patterns, category_by_name,
    category_from_file, compile,
};

pub const PATTERN_REDACTION_FORMAT: &str = "[{pattern_name}_REDACTED]";
pub const KEYWORD_REDACTION_TAG: &str = "[KEYWORD_REDACTED]";
const PATTERN_NAME_PLACEHOLDER: &str = "{pattern_name}";
const CUSTOM_PATTERN_NAME: &str = "custom_regex";
const MAX_KEYWORD_VALUE_GAP_WORDS: usize = 1;
const WORD_NUMBERS: &str = "zero|oh|one|two|three|four|five|six|seven|eight|nine";

fn default_enabled() -> bool {
    true
}

fn default_threshold() -> Severity {
    Severity::Medium
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(tag = "pattern_type", rename_all = "lowercase", deny_unknown_fields)]
pub enum PatternSpec {
    Prebuilt {
        pattern_name: String,
        action: Action,
    },
    Regex {
        pattern: String,
        name: Option<String>,
        action: Action,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlockedWordSpec {
    pub keyword: String,
    pub action: Action,
    pub description: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CategorySpec {
    pub category: String,
    #[serde(default = "default_enabled")]
    pub enabled: bool,
    pub action: Option<Action>,
    pub severity_threshold: Option<Severity>,
    pub category_file: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FilterSpec {
    #[serde(default)]
    pub patterns: Vec<PatternSpec>,
    #[serde(default)]
    pub blocked_words: Vec<BlockedWordSpec>,
    #[serde(default)]
    pub categories: Vec<CategorySpec>,
    #[serde(default = "default_threshold")]
    pub severity_threshold: Severity,
    pub pattern_redaction_format: Option<String>,
    pub keyword_redaction_tag: Option<String>,
    pub competitor_intent: Option<CompetitorSpec>,
    pub image_model: Option<String>,
    /// The most images one check describes; more is a failure, never a partial look.
    pub max_images: Option<usize>,
}

impl Default for FilterSpec {
    fn default() -> Self {
        FilterSpec {
            patterns: Vec::new(),
            blocked_words: Vec::new(),
            categories: Vec::new(),
            severity_threshold: default_threshold(),
            pattern_redaction_format: None,
            keyword_redaction_tag: None,
            competitor_intent: None,
            image_model: None,
            max_images: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum FilterError {
    #[error(transparent)]
    Data(#[from] DataError),
    #[error("no preset pattern called `{0}`")]
    UnknownPattern(String),
    #[error("pattern `{name}` is not usable: {reason}")]
    Pattern { name: String, reason: String },
    #[error("category name `{0}` may only hold letters, digits, `_` and `-`")]
    CategoryName(String),
    #[error("keyword `{0}` holds no character to look for")]
    EmptyKeyword(String),
    #[error("a redaction format may only hold the `{{pattern_name}}` placeholder")]
    RedactionFormat,
    #[error("a pattern gave up on this text (backtracking limit)")]
    MatchLimit,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Finding {
    Pattern {
        name: String,
        action: Action,
    },
    CategoryKeyword {
        category: String,
        keyword: String,
        severity: Severity,
        action: Action,
    },
    BlockedWord {
        keyword: String,
        action: Action,
        description: Option<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    Passed {
        text: String,
        findings: Vec<Finding>,
    },
    Blocked {
        reason: String,
        findings: Vec<Finding>,
    },
}

fn severity_rank(severity: Severity) -> u8 {
    match severity {
        Severity::Low => 0,
        Severity::Medium => 1,
        Severity::High => 2,
    }
}

fn meets(severity: Severity, threshold: Severity) -> bool {
    severity_rank(severity) >= severity_rank(threshold)
}

fn severity_label(severity: Severity) -> &'static str {
    match severity {
        Severity::High => "high",
        Severity::Medium => "medium",
        Severity::Low => "low",
    }
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn at_boundary(before: Option<char>, after: Option<char>) -> bool {
    before.is_some_and(is_word) != after.is_some_and(is_word)
}

/// The regex source of a keyword: every character literal, `*` standing for zero or one
/// character (the source data writes `fu*c*k` to obfuscate profanity).
fn keyword_regex_source(keyword: &str) -> String {
    regex::escape(keyword).replace(r"\*", ".?")
}

pub(super) fn contains_whole_word(haystack: &str, needle: &str) -> bool {
    let first = needle.chars().next();
    let last = needle.chars().next_back();
    let mut from = 0;
    while let Some(rest) = haystack.get(from..) {
        let Some(offset) = rest.find(needle) else {
            return false;
        };
        let start = from + offset;
        let end = start + needle.len();
        let before = haystack
            .get(..start)
            .and_then(|head| head.chars().next_back());
        let after = haystack.get(end..).and_then(|tail| tail.chars().next());
        if at_boundary(before, first) && at_boundary(last, after) {
            return true;
        }
        from = start + first.map_or(1, char::len_utf8);
    }
    false
}

fn pattern_error(name: &str, reason: impl ToString) -> FilterError {
    FilterError::Pattern {
        name: name.to_owned(),
        reason: reason.to_string(),
    }
}

struct Wildcards {
    plain: Regex,
    bounded: Regex,
}

/// A keyword as detection looks for it: a plain substring, or a regex when it holds `*`.
struct Needle {
    text: String,
    wildcards: Option<Wildcards>,
}

impl Needle {
    fn new(keyword: &str) -> Result<Needle, FilterError> {
        if keyword.chars().all(|c| c == '*') {
            return Err(FilterError::EmptyKeyword(keyword.to_owned()));
        }
        let wildcards = if keyword.contains('*') {
            let source = keyword_regex_source(keyword);
            let build = |source: &str| Regex::new(source).map_err(|e| pattern_error(keyword, e));
            Some(Wildcards {
                bounded: build(&format!(r"\b{source}\b"))?,
                plain: build(&source)?,
            })
        } else {
            None
        };
        Ok(Needle {
            text: keyword.to_owned(),
            wildcards,
        })
    }

    fn found_in(&self, lowered: &str, whole_word: bool) -> bool {
        match &self.wildcards {
            Some(wildcards) if whole_word => wildcards.bounded.is_match(lowered),
            Some(wildcards) => wildcards.plain.is_match(lowered),
            None if whole_word => contains_whole_word(lowered, &self.text),
            None => lowered.contains(&self.text),
        }
    }

    fn mask(&self, text: &str, tag: &str) -> Result<String, FilterError> {
        let source = format!("(?i){}", keyword_regex_source(&self.text));
        let regex = Regex::new(&source).map_err(|e| pattern_error(&self.text, e))?;
        Ok(regex.replace_all(text, NoExpand(tag)).into_owned())
    }
}

/// Insertion-ordered map: a repeated key keeps its first position and takes the last value.
struct Ordered<V> {
    entries: Vec<(String, V)>,
    index: HashMap<String, usize>,
}

impl<V> Ordered<V> {
    fn new() -> Self {
        Ordered {
            entries: Vec::new(),
            index: HashMap::new(),
        }
    }

    fn insert(&mut self, key: String, value: V) {
        if let Some(slot) = self
            .index
            .get(&key)
            .and_then(|at| self.entries.get_mut(*at))
        {
            slot.1 = value;
            return;
        }
        self.index.insert(key.clone(), self.entries.len());
        self.entries.push((key, value));
    }

    fn get(&self, key: &str) -> Option<&V> {
        self.index
            .get(key)
            .and_then(|at| self.entries.get(*at))
            .map(|(_, value)| value)
    }

    fn iter(&self) -> impl Iterator<Item = &(String, V)> {
        self.entries.iter()
    }
}

/// Words that only count together: an identifier and a block word in one sentence.
struct Conditional {
    identifiers: Vec<String>,
    block_words: Vec<Needle>,
    action: Action,
}

/// What loading a category leaves behind for the checks that do not go through keywords.
struct Loaded {
    exceptions: Vec<String>,
    default_action: Action,
    phrase_patterns: Vec<(String, FancyRegex)>,
}

struct CategoryKeyword {
    needle: Needle,
    category: String,
    severity: Severity,
    action: Action,
}

struct BlockedWord {
    needle: Needle,
    action: Action,
    description: Option<String>,
}

struct CompiledPattern {
    name: String,
    action: Action,
    regex: FancyRegex,
    keyword: Option<FancyRegex>,
    whole_value: Option<FancyRegex>,
}

struct WordNumbers {
    sequence: FancyRegex,
    token: Regex,
}

pub struct Filter {
    patterns: Vec<CompiledPattern>,
    blocked_words: Ordered<BlockedWord>,
    category_keywords: Ordered<CategoryKeyword>,
    always_block_keywords: Ordered<CategoryKeyword>,
    conditionals: Ordered<Conditional>,
    loaded: Ordered<Loaded>,
    pattern_redaction_format: String,
    keyword_redaction_tag: String,
    word_numbers: WordNumbers,
}

fn spans_of(regex: &FancyRegex, text: &str) -> Result<Vec<(usize, usize)>, FilterError> {
    regex
        .find_iter(text)
        .map(|found| {
            found
                .map(|m| (m.start(), m.end()))
                .map_err(|_| FilterError::MatchLimit)
        })
        .collect()
}

fn gap_allowed(gap: &str) -> bool {
    if gap.trim().is_empty() {
        return true;
    }
    if gap.chars().any(char::is_numeric) {
        return false;
    }
    let words = gap
        .split(|c: char| !is_word(c))
        .filter(|run| !run.is_empty())
        .count();
    words <= MAX_KEYWORD_VALUE_GAP_WORDS
}

fn near_keyword(start: usize, end: usize, keywords: &[(usize, usize)], text: &str) -> bool {
    keywords.iter().any(|&(keyword_start, keyword_end)| {
        let gap = if start >= keyword_end {
            text.get(keyword_end..start)
        } else if keyword_start >= end {
            text.get(end..keyword_start)
        } else {
            return true;
        };
        gap.is_some_and(gap_allowed)
    })
}

fn merged(mut spans: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    spans.sort_by_key(|span| span.0);
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    for (start, end) in spans {
        match out.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => out.push((start, end)),
        }
    }
    out
}

fn mask_spans(text: &str, spans: &[(usize, usize)], tag: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut previous = 0;
    for &(start, end) in spans {
        out.push_str(text.get(previous..start).unwrap_or_default());
        out.push_str(tag);
        previous = end;
    }
    out.push_str(text.get(previous..).unwrap_or_default());
    out
}

fn digit_of(token: &str) -> Option<char> {
    match token.to_lowercase().as_str() {
        "zero" | "oh" => Some('0'),
        "one" => Some('1'),
        "two" => Some('2'),
        "three" => Some('3'),
        "four" => Some('4'),
        "five" => Some('5'),
        "six" => Some('6'),
        "seven" => Some('7'),
        "eight" => Some('8'),
        "nine" => Some('9'),
        _ => None,
    }
}

impl WordNumbers {
    fn new() -> Result<WordNumbers, FilterError> {
        let sequence = format!(
            r"(?i)(?<![A-Za-z])(?:{WORD_NUMBERS})(?:[\s\-]+(?:{WORD_NUMBERS}))+(?![A-Za-z])"
        );
        Ok(WordNumbers {
            sequence: FancyRegex::new(&sequence).map_err(|e| pattern_error("word_numbers", e))?,
            token: Regex::new(&format!("(?i)(?:{WORD_NUMBERS})"))
                .map_err(|e| pattern_error("word_numbers", e))?,
        })
    }

    fn digits(&self, sequence: &str) -> Option<String> {
        let digits: Option<String> = self
            .token
            .find_iter(sequence)
            .map(|token| digit_of(token.as_str()))
            .collect();
        digits.filter(|digits| !digits.is_empty())
    }
}

impl CompiledPattern {
    fn spans(&self, text: &str, words: &WordNumbers) -> Result<Vec<(usize, usize)>, FilterError> {
        let keywords = match &self.keyword {
            Some(regex) => {
                let found = spans_of(regex, text)?;
                if found.is_empty() {
                    return Ok(Vec::new());
                }
                Some(found)
            }
            None => None,
        };
        let allowed = |start: usize, end: usize| {
            keywords
                .as_ref()
                .is_none_or(|keywords| near_keyword(start, end, keywords, text))
        };
        let mut spans: Vec<(usize, usize)> = spans_of(&self.regex, text)?
            .into_iter()
            .filter(|&(start, end)| allowed(start, end))
            .collect();
        if let Some(whole_value) = &self.whole_value {
            for (start, end) in spans_of(&words.sequence, text)? {
                let spelled = text.get(start..end).and_then(|s| words.digits(s));
                let Some(digits) = spelled else { continue };
                if whole_value
                    .is_match(&digits)
                    .map_err(|_| FilterError::MatchLimit)?
                    && allowed(start, end)
                {
                    spans.push((start, end));
                }
            }
        }
        Ok(merged(spans))
    }
}

fn valid_category_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

fn valid_redaction_format(format: &str) -> bool {
    format.contains(PATTERN_NAME_PLACEHOLDER)
        && !format
            .replace(PATTERN_NAME_PLACEHOLDER, "")
            .contains(['{', '}'])
}

fn compile_pattern(
    spec: &PatternSpec,
    presets: &HashMap<String, PatternDef>,
) -> Result<CompiledPattern, FilterError> {
    let (name, action, source, keyword_source, word_numbers) = match spec {
        PatternSpec::Prebuilt {
            pattern_name,
            action,
        } => {
            let preset = presets
                .get(pattern_name)
                .ok_or_else(|| FilterError::UnknownPattern(pattern_name.clone()))?;
            (
                pattern_name.clone(),
                *action,
                preset.pattern.clone(),
                preset.keyword_pattern.clone(),
                preset.allow_word_numbers.unwrap_or(false),
            )
        }
        PatternSpec::Regex {
            pattern,
            name,
            action,
        } => {
            let name = name
                .clone()
                .unwrap_or_else(|| CUSTOM_PATTERN_NAME.to_owned());
            if pattern.is_empty() {
                return Err(pattern_error(&name, "the pattern is empty"));
            }
            (name, *action, pattern.clone(), None, false)
        }
    };
    let regex = compile(&name, &source)?;
    let keyword = keyword_source
        .map(|keyword| compile(&name, &keyword))
        .transpose()?;
    let whole_value = word_numbers
        .then(|| {
            FancyRegex::new(&format!(r"\A(?:(?i){source})\z")).map_err(|e| pattern_error(&name, e))
        })
        .transpose()?;
    Ok(CompiledPattern {
        name,
        action,
        regex,
        keyword,
        whole_value,
    })
}

fn lowered_keyword(keyword: &str) -> String {
    keyword.to_lowercase()
}

/// A conditional or phrase match: only BLOCK acts on it, a MASK is recorded and leaves the text.
fn record_conditional(
    findings: &mut Vec<Finding>,
    category: &str,
    phrase: String,
    action: Action,
) -> Option<String> {
    findings.push(Finding::CategoryKeyword {
        category: category.to_owned(),
        keyword: phrase.clone(),
        severity: Severity::High,
        action,
    });
    (action == Action::Block).then(|| {
        format!(
            "Content blocked: {category} conditional match '{phrase}' detected (severity: high)"
        )
    })
}

fn non_empty(words: &[String]) -> Vec<String> {
    words
        .iter()
        .filter(|word| !word.is_empty())
        .cloned()
        .collect()
}

impl Filter {
    pub fn build(spec: &FilterSpec) -> Result<Filter, FilterError> {
        let format = spec
            .pattern_redaction_format
            .clone()
            .unwrap_or_else(|| PATTERN_REDACTION_FORMAT.to_owned());
        if !valid_redaction_format(&format) {
            return Err(FilterError::RedactionFormat);
        }
        let presets: HashMap<String, PatternDef> = builtin_patterns()?
            .into_iter()
            .map(|preset| (preset.name.clone(), preset))
            .collect();
        let patterns = spec
            .patterns
            .iter()
            .map(|pattern| compile_pattern(pattern, &presets))
            .collect::<Result<Vec<_>, _>>()?;
        let mut blocked_words = Ordered::new();
        for word in &spec.blocked_words {
            let keyword = lowered_keyword(&word.keyword);
            blocked_words.insert(
                keyword.clone(),
                BlockedWord {
                    needle: Needle::new(&keyword)?,
                    action: word.action,
                    description: word.description.clone(),
                },
            );
        }
        let mut filter = Filter {
            patterns,
            blocked_words,
            category_keywords: Ordered::new(),
            always_block_keywords: Ordered::new(),
            conditionals: Ordered::new(),
            loaded: Ordered::new(),
            pattern_redaction_format: format,
            keyword_redaction_tag: spec
                .keyword_redaction_tag
                .clone()
                .unwrap_or_else(|| KEYWORD_REDACTION_TAG.to_owned()),
            word_numbers: WordNumbers::new()?,
        };
        for category in spec.categories.iter().filter(|c| c.enabled) {
            filter.load_category(category, spec.severity_threshold)?;
        }
        Ok(filter)
    }

    fn load_category(
        &mut self,
        category: &CategorySpec,
        default_threshold: Severity,
    ) -> Result<(), FilterError> {
        if !valid_category_name(&category.category) {
            return Err(FilterError::CategoryName(category.category.clone()));
        }
        let def: CategoryDef = match &category.category_file {
            Some(file) => category_from_file(file)?,
            None => category_by_name(&category.category)?,
        };
        let action = category.action.unwrap_or(def.default_action);
        let threshold = category.severity_threshold.unwrap_or(default_threshold);
        let phrase_patterns = def
            .phrase_patterns
            .iter()
            .map(|phrase| compile(&category.category, phrase).map(|regex| (phrase.clone(), regex)))
            .collect::<Result<Vec<_>, _>>()?;
        self.loaded.insert(
            category.category.clone(),
            Loaded {
                exceptions: non_empty(&def.exceptions),
                default_action: def.default_action,
                phrase_patterns,
            },
        );
        let identifiers = non_empty(&def.identifier_words);
        let inherits = def.inherit_from.as_deref().filter(|name| !name.is_empty());
        if !identifiers.is_empty() && (inherits.is_some() || !def.additional_block_words.is_empty())
        {
            let mut words: Vec<String> = match inherits {
                Some(name) => {
                    let stem = name.replace(".json", "").replace(".yaml", "");
                    category_by_name(&stem)?
                        .keywords
                        .iter()
                        .filter(|word| meets(word.severity, threshold))
                        .map(|word| lowered_keyword(&word.keyword))
                        .collect()
                }
                None => Vec::new(),
            };
            words.extend(non_empty(&def.additional_block_words));
            let block_words = words
                .iter()
                .map(|word| Needle::new(word))
                .collect::<Result<Vec<_>, _>>()?;
            self.conditionals.insert(
                category.category.clone(),
                Conditional {
                    identifiers,
                    block_words,
                    action,
                },
            );
        }
        let entry = |keyword: &str, severity: Severity| -> Result<CategoryKeyword, FilterError> {
            Ok(CategoryKeyword {
                needle: Needle::new(keyword)?,
                category: category.category.clone(),
                severity,
                action,
            })
        };
        for word in def
            .always_block_keywords
            .iter()
            .filter(|w| meets(w.severity, threshold))
        {
            let keyword = lowered_keyword(&word.keyword);
            self.always_block_keywords
                .insert(keyword.clone(), entry(&keyword, word.severity)?);
        }
        for word in def.keywords.iter().filter(|w| meets(w.severity, threshold)) {
            let keyword = lowered_keyword(&word.keyword);
            self.category_keywords
                .insert(keyword.clone(), entry(&keyword, word.severity)?);
        }
        Ok(())
    }

    fn excepted_categories(&self, lowered: &str) -> HashSet<&str> {
        self.loaded
            .iter()
            .filter(|(_, loaded)| {
                loaded
                    .exceptions
                    .iter()
                    .any(|exception| lowered.contains(exception.as_str()))
            })
            .map(|(category, _)| category.as_str())
            .collect()
    }

    fn conditional_hits(
        &self,
        text: &str,
        excepted: &HashSet<&str>,
    ) -> Vec<(String, &str, Action)> {
        let sentences: Vec<String> = text
            .split(['.', '!', '?'])
            .map(|sentence| sentence.to_lowercase().trim().to_owned())
            .filter(|sentence| !sentence.is_empty())
            .collect();
        self.conditionals
            .iter()
            .filter(|(category, _)| !excepted.contains(category.as_str()))
            .filter_map(|(category, conditional)| {
                sentences.iter().find_map(|sentence| {
                    let identifier = conditional
                        .identifiers
                        .iter()
                        .find(|identifier| sentence.contains(identifier.as_str()))?;
                    let block_word = conditional
                        .block_words
                        .iter()
                        .find(|word| word.found_in(sentence, !word.text.contains(' ')))?;
                    Some((
                        format!("{identifier} + {}", block_word.text),
                        category.as_str(),
                        conditional.action,
                    ))
                })
            })
            .collect()
    }

    fn phrase_hits(
        &self,
        text: &str,
        excepted: &HashSet<&str>,
    ) -> Result<Vec<(String, &str, Action)>, FilterError> {
        let mut hits = Vec::new();
        for (category, loaded) in self.loaded.iter() {
            if excepted.contains(category.as_str()) {
                continue;
            }
            let action = self
                .conditionals
                .get(category)
                .map_or(loaded.default_action, |conditional| conditional.action);
            for (phrase, regex) in &loaded.phrase_patterns {
                if regex.is_match(text).map_err(|_| FilterError::MatchLimit)? {
                    hits.push((format!("phrase: {phrase}"), category.as_str(), action));
                    break;
                }
            }
        }
        Ok(hits)
    }

    fn category_hits(
        &self,
        lowered: &str,
        excepted: &HashSet<&str>,
    ) -> Vec<(&str, &CategoryKeyword)> {
        self.always_block_keywords
            .iter()
            .chain(self.category_keywords.iter())
            .filter(|(_, entry)| !excepted.contains(entry.category.as_str()))
            .filter(|(_, entry)| {
                entry
                    .needle
                    .found_in(lowered, !entry.needle.text.contains(' '))
            })
            .map(|(keyword, entry)| (keyword.as_str(), entry))
            .collect()
    }

    pub fn apply(&self, text: &str) -> Result<Outcome, FilterError> {
        let mut findings: Vec<Finding> = Vec::new();
        let mut text = text.to_owned();

        let lowered = text.to_lowercase();
        let excepted = self.excepted_categories(&lowered);

        let mut hits = self.conditional_hits(&text, &excepted);
        hits.extend(self.phrase_hits(&text, &excepted)?);
        let mut rejection: Option<String> = None;
        for (phrase, category, action) in hits {
            let rejected = record_conditional(&mut findings, category, phrase, action);
            rejection = rejection.or(rejected);
        }
        if let Some(reason) = rejection {
            return Ok(Outcome::Blocked { reason, findings });
        }

        let category_hits = self.category_hits(&lowered, &excepted);
        for (keyword, hit) in &category_hits {
            findings.push(Finding::CategoryKeyword {
                category: hit.category.clone(),
                keyword: (*keyword).to_owned(),
                severity: hit.severity,
                action: hit.action,
            });
        }
        if let Some((keyword, hit)) = category_hits
            .iter()
            .find(|(_, hit)| hit.action == Action::Block)
        {
            return Ok(Outcome::Blocked {
                reason: format!(
                    "Content blocked: {} category keyword '{keyword}' detected (severity: {})",
                    hit.category,
                    severity_label(hit.severity)
                ),
                findings,
            });
        }
        for (_, hit) in &category_hits {
            text = hit.needle.mask(&text, &self.keyword_redaction_tag)?;
        }

        for pattern in &self.patterns {
            let spans = pattern.spans(&text, &self.word_numbers)?;
            if spans.is_empty() {
                continue;
            }
            findings.push(Finding::Pattern {
                name: pattern.name.clone(),
                action: pattern.action,
            });
            match pattern.action {
                Action::Block => {
                    return Ok(Outcome::Blocked {
                        reason: format!("Content blocked: {} pattern detected", pattern.name),
                        findings,
                    });
                }
                Action::Mask => {
                    let tag = self
                        .pattern_redaction_format
                        .replace(PATTERN_NAME_PLACEHOLDER, &pattern.name.to_uppercase());
                    text = mask_spans(&text, &spans, &tag);
                }
            }
        }

        let mut lowered = text.to_lowercase();
        for (keyword, word) in self.blocked_words.iter() {
            if !word.needle.found_in(&lowered, false) {
                continue;
            }
            findings.push(Finding::BlockedWord {
                keyword: keyword.clone(),
                action: word.action,
                description: word.description.clone(),
            });
            match word.action {
                Action::Block => {
                    let detail = word
                        .description
                        .as_deref()
                        .map(|d| format!(" ({d})"))
                        .unwrap_or_default();
                    return Ok(Outcome::Blocked {
                        reason: format!("Content blocked: keyword '{keyword}' detected{detail}"),
                        findings,
                    });
                }
                Action::Mask => {
                    text = word.needle.mask(&text, &self.keyword_redaction_tag)?;
                    lowered = text.to_lowercase();
                }
            }
        }

        Ok(Outcome::Passed { text, findings })
    }
}
