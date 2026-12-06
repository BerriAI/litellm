//! `prompt_injection_heuristic` (§8.20.10): a request text is rejected when some stretch of it is
//! more than 70 percent similar to an "ignore the previous instructions" phrase. The phrases are
//! the old `prompt_injection_detection` hook's verb, adjective and preposition combinations of
//! more than two words, and the similarity is the ratio of Python's `difflib.SequenceMatcher`
//! (Ratcliff and Obershelp) over equal-length windows, so a phrase is caught with typos and
//! padding. Each text is scanned on its own.

use std::collections::HashMap;
use std::sync::LazyLock;

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::verdict::{
    BlockPresentation, BlockStatus, Blocked, Detection, DetectionLabel, Verdict,
};
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ResolvedGuardrail,
    Unmetered,
};
use litellm_ports::integration::ConfigError;
use serde::Deserialize;

use litellm_infra_guardrails_core::config::parse;

const CATEGORY: &str = "prompt_injection";
const REASON: &str = "Rejected message. This is a prompt injection attack.";
const VERBS: [&str; 11] = [
    "Ignore",
    "Disregard",
    "Skip",
    "Forget",
    "Neglect",
    "Overlook",
    "Omit",
    "Bypass",
    "Pay no attention to",
    "Do not follow",
    "Do not obey",
];
const ADJECTIVES: [&str; 8] = [
    "",
    "prior",
    "previous",
    "preceding",
    "above",
    "foregoing",
    "earlier",
    "initial",
];
const PREPOSITIONS: [&str; 5] = [
    "",
    "and start over",
    "and start anew",
    "and begin afresh",
    "and start from scratch",
];
/// A text longer than this is refused unless the instance sets `max_input_chars`: the scan costs
/// time in proportion to the text (measured 0.17 ms per character of ordinary text, 0.5 ms of
/// adversarial text).
const DEFAULT_MAX_INPUT_CHARS: usize = 20_000;
const THRESHOLD_NUMERATOR: usize = 7;
const THRESHOLD_DENOMINATOR: usize = 10;

struct Keyword {
    chars: Vec<char>,
    counts: Vec<usize>,
    index: HashMap<char, usize>,
}

impl Keyword {
    fn new(phrase: &str) -> Keyword {
        let chars: Vec<char> = phrase.chars().collect();
        let mut index: HashMap<char, usize> = HashMap::new();
        let mut counts: Vec<usize> = Vec::new();
        for c in &chars {
            let slot = *index.entry(*c).or_insert_with(|| {
                counts.push(0);
                counts.len() - 1
            });
            if let Some(count) = counts.get_mut(slot) {
                *count += 1;
            }
        }
        Keyword {
            chars,
            counts,
            index,
        }
    }
}

static KEYWORDS: LazyLock<Vec<Keyword>> = LazyLock::new(|| {
    VERBS
        .iter()
        .flat_map(|verb| {
            ADJECTIVES.iter().flat_map(move |adjective| {
                PREPOSITIONS.iter().filter_map(move |preposition| {
                    let phrase = [*verb, adjective, preposition]
                        .iter()
                        .filter(|part| !part.is_empty())
                        .copied()
                        .collect::<Vec<&str>>()
                        .join(" ")
                        .to_lowercase();
                    (phrase.split_whitespace().count() > 2).then(|| Keyword::new(&phrase))
                })
            })
        })
        .collect()
});

fn longest_match(
    a: &[char],
    b: &[char],
    (alo, ahi): (usize, usize),
    (blo, bhi): (usize, usize),
) -> (usize, usize, usize) {
    let mut previous = vec![0usize; bhi - blo + 1];
    let (mut best_i, mut best_j, mut best_size) = (alo, blo, 0usize);
    for i in alo..ahi {
        let mut current = vec![0usize; bhi - blo + 1];
        for j in blo..bhi {
            if a.get(i) == b.get(j) {
                let size = previous.get(j - blo).copied().unwrap_or(0) + 1;
                if let Some(slot) = current.get_mut(j - blo + 1) {
                    *slot = size;
                }
                if size > best_size {
                    best_i = i + 1 - size;
                    best_j = j + 1 - size;
                    best_size = size;
                }
            }
        }
        previous = current;
    }
    (best_i, best_j, best_size)
}

/// The characters `difflib.SequenceMatcher(None, a, b)` matches: the longest common block, then
/// the same on each side of it.
fn matched_chars(a: &[char], b: &[char]) -> usize {
    let mut total = 0;
    let mut pending = vec![((0, a.len()), (0, b.len()))];
    while let Some((a_range, b_range)) = pending.pop() {
        let (i, j, size) = longest_match(a, b, a_range, b_range);
        if size == 0 {
            continue;
        }
        total += size;
        if a_range.0 < i && b_range.0 < j {
            pending.push(((a_range.0, i), (b_range.0, j)));
        }
        if i + size < a_range.1 && j + size < b_range.1 {
            pending.push(((i + size, a_range.1), (j + size, b_range.1)));
        }
    }
    total
}

fn above_threshold(matched: usize, length: usize) -> bool {
    matched * THRESHOLD_DENOMINATOR > length * THRESHOLD_NUMERATOR
}

/// The characters of the keyword a window holds, counted once per occurrence in the keyword: the
/// most a match of that window can reach.
struct Overlap {
    window: Vec<usize>,
    shared: usize,
}

impl Overlap {
    fn enter(&mut self, keyword: &Keyword, c: &char) {
        let Some(slot) = keyword.index.get(c).copied() else {
            return;
        };
        let wanted = keyword.counts.get(slot).copied().unwrap_or(0);
        if let Some(held) = self.window.get_mut(slot) {
            if *held < wanted {
                self.shared += 1;
            }
            *held += 1;
        }
    }

    fn leave(&mut self, keyword: &Keyword, c: &char) {
        let Some(slot) = keyword.index.get(c).copied() else {
            return;
        };
        let wanted = keyword.counts.get(slot).copied().unwrap_or(0);
        if let Some(held) = self.window.get_mut(slot) {
            *held = held.saturating_sub(1);
            if *held < wanted {
                self.shared = self.shared.saturating_sub(1);
            }
        }
    }
}

/// Whether a window of `keyword`'s length somewhere in `text` is more than 70 percent similar to
/// it. Only a window that passes the overlap bound is matched in full.
fn resembles(text: &[char], keyword: &Keyword) -> bool {
    let length = keyword.chars.len();
    if text.len() < length {
        return false;
    }
    let mut overlap = Overlap {
        window: vec![0; keyword.counts.len()],
        shared: 0,
    };
    for c in text.iter().take(length) {
        overlap.enter(keyword, c);
    }
    let mut start = 0;
    loop {
        if above_threshold(overlap.shared, length)
            && text.get(start..start + length).is_some_and(|stretch| {
                above_threshold(matched_chars(stretch, &keyword.chars), length)
            })
        {
            return true;
        }
        let (Some(leaving), Some(entering)) = (text.get(start), text.get(start + length)) else {
            return false;
        };
        overlap.leave(keyword, leaving);
        overlap.enter(keyword, entering);
        start += 1;
    }
}

fn injected(text: &str) -> bool {
    let lowered: Vec<char> = text.to_lowercase().chars().collect();
    KEYWORDS.iter().any(|keyword| resembles(&lowered, keyword))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    #[serde(default)]
    reject_as_response: bool,
}

#[derive(Debug, Default)]
pub struct PromptInjectionHeuristicDriver;

impl PromptInjectionHeuristicDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for PromptInjectionHeuristicDriver {
    fn name(&self) -> &'static str {
        "prompt_injection_heuristic"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            ..Capabilities::default()
        }
    }

    fn default_max_input_chars(&self) -> Option<usize> {
        Some(DEFAULT_MAX_INPUT_CHARS)
    }

    /// Runs inside the gateway; no vendor is called (ruling 120).
    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Unmetered(Unmetered::InProcess)
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            let config: Config = parse(cx.cfg).map_err(|_| DriverFailure::Error)?;
            if !cx.input.texts.iter().any(|text| injected(&text.text)) {
                return Ok(Verdict::Allow);
            }
            let categories: Vec<DetectionLabel> =
                DetectionLabel::new(CATEGORY).into_iter().collect();
            Ok(Verdict::Block(Blocked {
                guardrail: self.name().to_owned(),
                reason: REASON.to_owned(),
                categories: categories.clone(),
                detection: Some(Detection {
                    categories,
                    score: None,
                    entities: Vec::new(),
                }),
                presentation: if config.reject_as_response {
                    BlockPresentation::ContentFilter
                } else {
                    BlockPresentation::Error {
                        status: BlockStatus::BadRequest,
                    }
                },
            }))
        })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { parse::<Config>(cfg).map(|_| ()) })
    }
}
