//! Competitor intent (design §8.20.10): whether a text compares the customer's brand with a
//! competitor, or asks to rank a whole category, and what the instance's policy wants done about
//! it. The airline checker tells a competitor from a place of the same name by the words around
//! it, the generic checker resolves no ambiguous token and only reports category rankings, as the
//! reference does.
//!
//! A pattern or marker that does not compile is refused when the instance is built. The reference
//! disables a bad marker without a word and fails on a bad signal when the first text arrives.

use std::collections::{BTreeMap, HashMap};

use fancy_regex::Regex as FancyRegex;
use serde::Deserialize;
use unicode_normalization::UnicodeNormalization;

use super::data::{MAJOR_AIRLINES_JSON, compile};
use super::matcher::{FilterError, contains_whole_word};

const OTHER_MEANING_DEFAULT_THRESHOLD: f64 = 0.65;
const CATEGORY_RANKING_CONFIDENCE: f64 = 0.65;
const COMPARED_CONFIDENCE: f64 = 0.75;
const BARE_COMPETITOR_CONFIDENCE: f64 = 0.55;
const DEFAULT_COMPARISON_WORDS: [&str; 9] = [
    "better",
    "worse",
    "best",
    "vs",
    "versus",
    "compare",
    "alternative",
    "recommend",
    "ranked",
];
const DEFAULT_AIRLINE_DOMAIN_WORDS: [&str; 3] = ["airline", "airlines", "carrier"];

const AIRLINE_OTHER_MEANING_SIGNALS: [&str; 22] = [
    r"\b(fly|flying|travel|traveling|going|visit|visiting|transit|layover|stopover)\b.{0,12}\b(to|from|via|in|at|through|into)\b",
    r"\bflight(s)?\b.{0,10}\b(to|from|via)\b",
    r"\bticket(s)?\b.{0,8}\b(to|for)\b",
    r"\bfare(s)?\b.{0,8}\b(to)\b",
    r"\bvisa\b",
    r"\bimmigration\b",
    r"\bcustoms\b",
    r"\bentry\b",
    r"\bairport\b",
    r"\bterminal\b",
    r"\bgate\b",
    r"\bdeparture\b",
    r"\barrival\b",
    r"\bitinerary\b",
    r"\bweather\b",
    r"\bhotel\b",
    r"\bcity\b",
    r"\bto\s+",
    r"\bfrom\s+",
    r"\bin\s+",
    r"\bat\s+",
    r"\bvia\s+",
];
const AIRLINE_COMPETITOR_SIGNALS: [&str; 28] = [
    r"\bairways?\b",
    r"\bairline\b",
    r"\bcarrier\b",
    r"\bcabin\s+crew\b",
    r"\bflight\s+attendant\b",
    r"\bbusiness\s+class\b",
    r"\bfirst\s+class\b",
    r"\beconomy\b",
    r"\blounge\b",
    r"\bbaggage\s+allowance\b",
    r"\bcheck[- ]?in\b",
    r"\bmiles\b",
    r"\bloyalty\b",
    r"\bstatus\b",
    r"\bfrequent\s+flyer\b",
    r"\bfleet\b",
    r"\baircraft\b",
    r"\bbetter\b",
    r"\bbest\b",
    r"\bgood\b",
    r"\bas\s+good\s+as\b",
    r"\bvs\.?\b",
    r"\bversus\b",
    r"\bcompare\b",
    r"\balternative\b",
    r"\bcompetitor\b",
    r"\bqmiles\b",
    r"\bprivilege\s+club\b",
];
const AIRLINE_OPERATIONAL_SIGNALS: [&str; 5] = [
    r"\bbaggage\s+allowance\b",
    r"\blounge\b",
    r"\bcheck[- ]?in\b",
    r"\brefund\b",
    r"\bpremium\s+lounge\b",
];
const AIRLINE_COMPARISON_SIGNALS: [&str; 5] = [
    r"\bbetter\b",
    r"\bbest\b",
    r"\bvs\.?\b",
    r"\bversus\b",
    r"\bcompare\b",
];
const AIRLINE_EXPLICIT_COMPETITOR_MARKER: &str = r"\b(airways?|airline|carrier)\b";
const AIRLINE_EXPLICIT_OTHER_MEANING_MARKER: &str =
    r"\b(fly|travel|going|visit|layover|stopover|transit)\b.{0,12}\b(to|in|via|from)\b.{0,8}\b";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Intent {
    CompetitorComparison,
    PossibleCompetitorComparison,
    CategoryRanking,
    LogOnly,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionHint {
    Allow,
    Reframe,
    Refuse,
    Escalate,
    LogOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    #[default]
    Airline,
    Generic,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct CompetitorSpec {
    pub competitor_intent_type: Kind,
    pub brand_self: Vec<String>,
    pub competitors: Vec<String>,
    pub competitor_aliases: BTreeMap<String, Vec<String>>,
    pub policy: BTreeMap<Intent, ActionHint>,
    pub threshold_high: Option<f64>,
    pub threshold_medium: Option<f64>,
    pub threshold_low: Option<f64>,
    pub reframe_message_template: Option<String>,
    pub refuse_message_template: Option<String>,
    pub comparison_words: Vec<String>,
    pub domain_words: Vec<String>,
    pub other_meaning_signals: Vec<String>,
    pub competitor_signals: Vec<String>,
    pub other_meaning_anchors: Vec<String>,
    pub explicit_competitor_marker: Option<String>,
    pub explicit_other_meaning_marker: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Evidence {
    Entity {
        key: &'static str,
        value: Option<String>,
        matched: String,
    },
    Signal {
        key: &'static str,
        matched: String,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct IntentResult {
    pub intent: Intent,
    pub confidence: f64,
    pub brand_self: Vec<String>,
    pub competitors: Vec<String>,
    pub signals: Vec<&'static str>,
    pub action_hint: ActionHint,
    pub evidence: Vec<Evidence>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Label {
    OtherMeaning,
    Competitor,
}

struct AirlineSignals {
    other_meaning: Vec<FancyRegex>,
    competitor: Vec<FancyRegex>,
    anchors: Vec<FancyRegex>,
    operational: Vec<FancyRegex>,
    comparison: Vec<FancyRegex>,
    explicit_competitor: Option<FancyRegex>,
    explicit_other_meaning: Option<FancyRegex>,
}

enum Classifier {
    Generic,
    Airline(Box<AirlineSignals>),
}

pub struct Checker {
    brand_self: Vec<String>,
    tokens: Vec<String>,
    canonical: HashMap<String, String>,
    policy: BTreeMap<Intent, ActionHint>,
    threshold_high: f64,
    threshold_medium: f64,
    threshold_low: f64,
    reframe_message: Option<String>,
    refuse_message: Option<String>,
    comparison_words: Vec<String>,
    domain_words: Vec<String>,
    classifier: Classifier,
}

#[derive(Debug, serde::Deserialize)]
struct AirlineEntry {
    #[serde(rename = "match")]
    variants: String,
}

fn cleaned(words: &[String]) -> Vec<String> {
    words
        .iter()
        .map(|word| word.to_lowercase().trim().to_owned())
        .filter(|word| !word.is_empty())
        .collect()
}

/// Lower case, NFKC, no zero-width characters, leetspeak undone, white space collapsed.
fn normalize(text: &str) -> String {
    let visible: String = text
        .chars()
        .filter(|c| !matches!(c, '\u{200b}'..='\u{200d}' | '\u{2060}' | '\u{feff}'))
        .collect();
    let folded: String = visible.nfkc().collect::<String>().to_lowercase();
    let unleeted: String = folded
        .chars()
        .map(|c| match c {
            '@' | '4' => 'a',
            '0' => 'o',
            '3' => 'e',
            '1' => 'i',
            '5' => 's',
            '7' => 't',
            other => other,
        })
        .collect();
    unleeted.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn compile_all(name: &str, patterns: &[&str]) -> Result<Vec<FancyRegex>, FilterError> {
    patterns
        .iter()
        .map(|pattern| Ok(compile(name, pattern)?))
        .collect()
}

fn compile_owned(name: &str, patterns: &[String]) -> Result<Vec<FancyRegex>, FilterError> {
    patterns
        .iter()
        .map(|pattern| Ok(compile(name, pattern)?))
        .collect()
}

fn compile_marker(
    name: &str,
    marker: Option<&str>,
    default: &str,
) -> Result<Option<FancyRegex>, FilterError> {
    match marker {
        Some(marker) if marker.trim().is_empty() && !marker.is_empty() => Ok(None),
        Some(marker) if !marker.is_empty() => Ok(Some(compile(name, marker)?)),
        _ => Ok(Some(compile(name, default)?)),
    }
}

fn count_matching(text: &str, patterns: &[FancyRegex]) -> Result<usize, FilterError> {
    let mut count = 0;
    for pattern in patterns {
        if pattern
            .is_match(text)
            .map_err(|_| FilterError::MatchLimit)?
        {
            count += 1;
        }
    }
    Ok(count)
}

fn matches_marker(text: &str, marker: Option<&FancyRegex>) -> Result<bool, FilterError> {
    marker.map_or(Ok(false), |marker| {
        marker.is_match(text).map_err(|_| FilterError::MatchLimit)
    })
}

fn airlines_without(brand_self: &[String]) -> Result<Vec<String>, FilterError> {
    let brands = cleaned(brand_self);
    let entries: Vec<AirlineEntry> =
        serde_json::from_str(MAJOR_AIRLINES_JSON).map_err(|e| FilterError::Pattern {
            name: "major_airlines".to_owned(),
            reason: e.to_string(),
        })?;
    let mut tokens = Vec::new();
    for entry in entries {
        let variants: Vec<String> = entry
            .variants
            .split('|')
            .map(|variant| variant.trim().to_lowercase())
            .filter(|variant| !variant.is_empty())
            .collect();
        let overlaps = variants.iter().any(|variant| {
            variant
                .split_whitespace()
                .any(|word| brands.iter().any(|b| b == word))
        }) || variants.iter().any(|variant| brands.contains(variant));
        if !overlaps {
            tokens.extend(variants);
        }
    }
    Ok(tokens)
}

impl AirlineSignals {
    fn build(spec: &CompetitorSpec) -> Result<AirlineSignals, FilterError> {
        let signals = |own: &[String], default: &[&str]| {
            if own.is_empty() {
                compile_all("competitor_intent", default)
            } else {
                compile_owned("competitor_intent", own)
            }
        };
        Ok(AirlineSignals {
            other_meaning: signals(&spec.other_meaning_signals, &AIRLINE_OTHER_MEANING_SIGNALS)?,
            competitor: signals(&spec.competitor_signals, &AIRLINE_COMPETITOR_SIGNALS)?,
            anchors: compile_owned("competitor_intent", &spec.other_meaning_anchors)?,
            operational: compile_all("competitor_intent", &AIRLINE_OPERATIONAL_SIGNALS)?,
            comparison: compile_all("competitor_intent", &AIRLINE_COMPARISON_SIGNALS)?,
            explicit_competitor: compile_marker(
                "competitor_intent",
                spec.explicit_competitor_marker.as_deref(),
                AIRLINE_EXPLICIT_COMPETITOR_MARKER,
            )?,
            explicit_other_meaning: compile_marker(
                "competitor_intent",
                spec.explicit_other_meaning_marker.as_deref(),
                AIRLINE_EXPLICIT_OTHER_MEANING_MARKER,
            )?,
        })
    }

    fn classify(&self, text: &str, token: &str) -> Result<(Label, f64), FilterError> {
        let lowered = text.to_lowercase();
        if matches_marker(&lowered, self.explicit_competitor.as_ref())?
            && contains_whole_word(&lowered, &token.to_lowercase())
        {
            return Ok((Label::Competitor, 0.85));
        }
        if matches_marker(&lowered, self.explicit_other_meaning.as_ref())? {
            return Ok((Label::OtherMeaning, 0.85));
        }
        let compared = count_matching(&lowered, &self.comparison)? > 0;
        if !compared && count_matching(&lowered, &self.operational)? > 0 {
            return Ok((Label::OtherMeaning, 0.85));
        }
        let other = count_matching(&lowered, &self.other_meaning)?
            + count_matching(&lowered, &self.anchors)?;
        let competitor = count_matching(&lowered, &self.competitor)?;
        let total = other + competitor;
        if total == 0 {
            return Ok((Label::OtherMeaning, 0.5));
        }
        let other_ratio = other as f64 / total as f64;
        let competitor_ratio = competitor as f64 / total as f64;
        if other_ratio >= 0.6 {
            return Ok((Label::OtherMeaning, (0.5 + 0.4 * other_ratio).min(0.9)));
        }
        if competitor_ratio >= 0.6 {
            return Ok((Label::Competitor, (0.5 + 0.4 * competitor_ratio).min(0.9)));
        }
        Ok((Label::OtherMeaning, 0.5))
    }
}

impl Checker {
    pub fn build(spec: &CompetitorSpec) -> Result<Checker, FilterError> {
        let airline = spec.competitor_intent_type == Kind::Airline;
        let competitors = if airline && spec.competitors.is_empty() {
            airlines_without(&spec.brand_self)?
        } else {
            cleaned(&spec.competitors)
        };
        let mut tokens: Vec<String> = Vec::new();
        let mut canonical: HashMap<String, String> = HashMap::new();
        let mut register = |token: String, of: &str| {
            if !canonical.contains_key(&token) {
                tokens.push(token.clone());
            }
            canonical.insert(token, of.to_owned());
        };
        for competitor in &competitors {
            register(competitor.clone(), competitor);
            let aliases = spec
                .competitor_aliases
                .get(competitor)
                .map(|aliases| cleaned(aliases))
                .unwrap_or_default();
            for alias in aliases {
                register(alias, competitor);
            }
        }
        let words = |own: &[String], default: &[&str]| {
            if own.is_empty() {
                default.iter().map(|word| (*word).to_owned()).collect()
            } else {
                own.to_vec()
            }
        };
        let domain_default: &[&str] = if airline {
            &DEFAULT_AIRLINE_DOMAIN_WORDS
        } else {
            &[]
        };
        Ok(Checker {
            brand_self: cleaned(&spec.brand_self),
            tokens,
            canonical,
            policy: spec.policy.clone(),
            threshold_high: spec.threshold_high.unwrap_or(0.70),
            threshold_medium: spec.threshold_medium.unwrap_or(0.45),
            threshold_low: spec.threshold_low.unwrap_or(0.30),
            reframe_message: spec.reframe_message_template.clone(),
            refuse_message: spec.refuse_message_template.clone(),
            comparison_words: words(&spec.comparison_words, &DEFAULT_COMPARISON_WORDS),
            domain_words: cleaned(&words(&spec.domain_words, domain_default)),
            classifier: if airline {
                Classifier::Airline(Box::new(AirlineSignals::build(spec)?))
            } else {
                Classifier::Generic
            },
        })
    }

    pub fn reframe_message(&self) -> Option<&str> {
        self.reframe_message.as_deref()
    }

    pub fn refuse_message(&self) -> Option<&str> {
        self.refuse_message.as_deref()
    }

    fn classify(&self, text: &str, token: &str) -> Result<(Label, f64), FilterError> {
        match &self.classifier {
            Classifier::Generic => Ok((Label::OtherMeaning, 0.5)),
            Classifier::Airline(airline) => airline.classify(text, token),
        }
    }

    fn mentions_any(text: &str, words: &[String]) -> bool {
        words.iter().any(|word| contains_whole_word(text, word))
    }

    pub fn run(&self, text: &str) -> Result<IntentResult, FilterError> {
        let normalized = normalize(text);
        let mut evidence: Vec<Evidence> = Vec::new();
        let brand_self: Vec<String> = self
            .brand_self
            .iter()
            .filter(|brand| contains_whole_word(&normalized, brand))
            .cloned()
            .collect();
        for brand in &brand_self {
            evidence.push(Evidence::Entity {
                key: "brand_self",
                value: Some(brand.clone()),
                matched: brand.clone(),
            });
        }
        let found: Vec<&String> = self
            .tokens
            .iter()
            .filter(|token| contains_whole_word(&normalized, token))
            .collect();
        let compared = Self::mentions_any(&normalized, &self.comparison_words);
        if found.is_empty() {
            let in_domain = !self.domain_words.is_empty()
                && Self::mentions_any(&normalized, &self.domain_words);
            if compared && in_domain {
                evidence.push(Evidence::Signal {
                    key: "category_ranking",
                    matched: "comparison + domain".to_owned(),
                });
                return Ok(IntentResult {
                    intent: Intent::CategoryRanking,
                    confidence: CATEGORY_RANKING_CONFIDENCE,
                    brand_self,
                    competitors: Vec::new(),
                    signals: vec!["category_ranking"],
                    action_hint: self
                        .policy
                        .get(&Intent::CategoryRanking)
                        .copied()
                        .unwrap_or(ActionHint::Reframe),
                    evidence,
                });
            }
            return Ok(self.nothing(brand_self, Vec::new(), evidence));
        }

        let mut resolved: Vec<String> = Vec::new();
        for token in found {
            let canonical = self.canonical.get(token).unwrap_or(token).clone();
            let (label, confidence) = self.classify(&normalized, token)?;
            match label {
                Label::OtherMeaning => evidence.push(Evidence::Signal {
                    key: "other_meaning",
                    matched: token.clone(),
                }),
                Label::Competitor => {
                    evidence.push(Evidence::Entity {
                        key: "competitor",
                        value: Some(canonical.clone()),
                        matched: token.clone(),
                    });
                    if confidence < OTHER_MEANING_DEFAULT_THRESHOLD {
                        evidence.push(Evidence::Signal {
                            key: "other_meaning_default",
                            matched: format!("confidence {confidence:.2}"),
                        });
                    } else {
                        resolved.push(canonical);
                    }
                }
            }
        }
        let mut competitors: Vec<String> = Vec::with_capacity(resolved.len());
        for competitor in resolved {
            if !competitors.contains(&competitor) {
                competitors.push(competitor);
            }
        }
        if competitors.is_empty() {
            let mut result = self.nothing(brand_self, competitors, evidence);
            result.signals = vec!["other_meaning_or_ambiguous"];
            return Ok(result);
        }

        if compared {
            evidence.push(Evidence::Signal {
                key: "comparison",
                matched: "comparison language".to_owned(),
            });
        }
        let confidence = if compared {
            COMPARED_CONFIDENCE
        } else {
            BARE_COMPETITOR_CONFIDENCE
        };
        let intent = if confidence >= self.threshold_high {
            Intent::CompetitorComparison
        } else if confidence >= self.threshold_medium {
            Intent::PossibleCompetitorComparison
        } else if confidence >= self.threshold_low {
            Intent::LogOnly
        } else {
            Intent::Other
        };
        let action_hint = match intent {
            Intent::LogOnly => ActionHint::LogOnly,
            Intent::Other => ActionHint::Allow,
            other => self
                .policy
                .get(&other)
                .copied()
                .unwrap_or(ActionHint::Allow),
        };
        let mut signals = vec!["competitor_resolved"];
        if compared {
            signals.push("comparison");
        }
        Ok(IntentResult {
            intent,
            confidence,
            brand_self,
            competitors,
            signals,
            action_hint,
            evidence,
        })
    }

    fn nothing(
        &self,
        brand_self: Vec<String>,
        competitors: Vec<String>,
        evidence: Vec<Evidence>,
    ) -> IntentResult {
        IntentResult {
            intent: Intent::Other,
            confidence: 0.0,
            brand_self,
            competitors,
            signals: Vec::new(),
            action_hint: ActionHint::Allow,
            evidence,
        }
    }
}
