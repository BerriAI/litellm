//! Banned-word matching (`banned_keywords`, `blocked_words`): one Aho-Corasick automaton over
//! the normalized, case-folded word list, linear in the input length.

use std::ops::Range;

use aho_corasick::{AhoCorasick, MatchKind};

use super::Normalized;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatchMode {
    /// A word matches anywhere, ignoring case.
    SubstringCaseInsensitive,
    /// A word matches only when not embedded in a longer word, ignoring case. Scripts written
    /// without spaces (Han, Kana, Hangul, Thai) have no word boundaries and match as substrings.
    WholeWord,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordMatch {
    /// Index of the matched word in the list given to [`matcher`].
    pub word: usize,
    pub range: Range<usize>,
}

#[derive(Debug, thiserror::Error)]
#[error("word list could not be compiled: {0}")]
pub struct WordsError(#[from] aho_corasick::BuildError);

pub struct WordMatcher {
    automaton: AhoCorasick,
    word_of_pattern: Vec<usize>,
    mode: MatchMode,
}

/// Empty words are ignored.
pub fn matcher(words: &[String], mode: MatchMode) -> Result<WordMatcher, WordsError> {
    let (patterns, word_of_pattern): (Vec<String>, Vec<usize>) = words
        .iter()
        .enumerate()
        .map(|(i, w)| (Normalized::new(w, true).text.into_owned(), i))
        .filter(|(p, _)| !p.is_empty())
        .unzip();
    let automaton = AhoCorasick::builder()
        .match_kind(MatchKind::Standard)
        .build(&patterns)?;
    Ok(WordMatcher {
        automaton,
        word_of_pattern,
        mode,
    })
}

fn is_unsegmented(c: char) -> bool {
    matches!(
        c,
        '\u{0E00}'..='\u{0E7F}'
            | '\u{2E80}'..='\u{9FFF}'
            | '\u{AC00}'..='\u{D7AF}'
            | '\u{F900}'..='\u{FAFF}'
            | '\u{20000}'..='\u{2FA1F}'
    )
}

fn is_word_char(c: char) -> bool {
    c == '_' || (c.is_alphanumeric() && !is_unsegmented(c))
}

fn bounded(text: &str, range: &Range<usize>) -> bool {
    let first = text.get(range.start..).and_then(|t| t.chars().next());
    let last = text.get(..range.end).and_then(|t| t.chars().next_back());
    let before = text.get(..range.start).and_then(|t| t.chars().next_back());
    let after = text.get(range.end..).and_then(|t| t.chars().next());
    let start_ok = match (before, first) {
        (Some(b), Some(f)) => !(is_word_char(b) && is_word_char(f)),
        _ => true,
    };
    let end_ok = match (last, after) {
        (Some(l), Some(a)) => !(is_word_char(l) && is_word_char(a)),
        _ => true,
    };
    start_ok && end_ok
}

impl WordMatcher {
    /// Every occurrence, overlapping ones included, as ranges into `text`.
    pub fn find_all(&self, text: &str) -> Vec<WordMatch> {
        let normalized = Normalized::new(text, true);
        let folded = normalized.text.as_ref();
        self.automaton
            .find_overlapping_iter(folded)
            .filter(|m| {
                self.mode == MatchMode::SubstringCaseInsensitive || bounded(folded, &m.range())
            })
            .filter_map(|m| {
                Some(WordMatch {
                    word: *self.word_of_pattern.get(m.pattern().as_usize())?,
                    range: normalized.original(m.range()),
                })
            })
            .collect()
    }

    pub fn is_match(&self, text: &str) -> bool {
        let normalized = Normalized::new(text, true);
        let folded = normalized.text.as_ref();
        match self.mode {
            MatchMode::SubstringCaseInsensitive => self.automaton.is_match(folded),
            MatchMode::WholeWord => self
                .automaton
                .find_overlapping_iter(folded)
                .any(|m| bounded(folded, &m.range())),
        }
    }
}
