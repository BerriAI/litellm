//! SRT and WebVTT documents synthesized from timestamped transcription tokens, for an upstream that
//! answers tokens and no subtitles (reference `litellm/litellm_core_utils/audio_utils/
//! subtitle_utils.py`, read 2026-12-04). Subword tokens are merged into words, words are grouped
//! into cues, and a cue breaks at a speaker change, a silence of `CUE_GAP_MS`, a display width over
//! `CUE_MAX_CHARS`, a span over `CUE_MAX_DURATION_MS`, or after a sentence end. A word without a
//! timestamp stays in the cue around it, a cue with no timestamp at all is dropped.

const CUE_MAX_CHARS: usize = 84;
const CUE_MAX_DURATION_MS: i64 = 7000;
const CUE_GAP_MS: i64 = 700;
const SENTENCE_END: [char; 12] = [
    '.', '!', '?', '。', '！', '？', '؟', '۔', '।', '॥', '։', '።',
];
const CJK_RANGES: [(u32, u32); 6] = [
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
    (0x3040, 0x309F),
    (0x30A0, 0x30FF),
    (0x31F0, 0x31FF),
];
const CJK_NO_BREAK_BEFORE: &str = "、。，．！？：；・ー…」』）〉》】〕";
const CJK_NO_BREAK_AFTER: &str = "「『（〈《【〔";
/// The blocks of Unicode East Asian Wide and Fullwidth characters, which take two display columns
/// (by block, not the per-character property table, which no dependency here carries).
const WIDE_RANGES: [(u32, u32); 24] = [
    (0x1100, 0x115F),
    (0x231A, 0x231B),
    (0x2329, 0x232A),
    (0x23E9, 0x23EC),
    (0x2E80, 0x303E),
    (0x3041, 0x33FF),
    (0x3400, 0x4DBF),
    (0x4E00, 0xA4CF),
    (0xA960, 0xA97F),
    (0xAC00, 0xD7A3),
    (0xF900, 0xFAFF),
    (0xFE10, 0xFE19),
    (0xFE30, 0xFE6F),
    (0xFF00, 0xFF60),
    (0xFFE0, 0xFFE6),
    (0x16FE0, 0x16FE4),
    (0x17000, 0x18CD5),
    (0x1B000, 0x1B2FB),
    (0x1F300, 0x1F64F),
    (0x1F680, 0x1F6FF),
    (0x1F900, 0x1F9FF),
    (0x1FA70, 0x1FAFF),
    (0x20000, 0x2FFFD),
    (0x30000, 0x3FFFD),
];

/// The speaker of a token: a label or a number.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Speaker {
    Label(String),
    Number(i64),
}

/// One timestamped piece of a transcript.
#[derive(Debug, Clone)]
pub(super) struct Token {
    pub text: String,
    pub start_ms: Option<i64>,
    pub end_ms: Option<i64>,
    pub speaker: Option<Speaker>,
}

struct Word {
    text: String,
    start_ms: Option<i64>,
    end_ms: Option<i64>,
    speaker: Option<Speaker>,
}

struct Cue {
    start_ms: i64,
    end_ms: i64,
    text: String,
}

fn in_ranges(c: char, ranges: &[(u32, u32)]) -> bool {
    let code = u32::from(c);
    ranges
        .iter()
        .any(|&(low, high)| (low..=high).contains(&code))
}

fn is_cjk_boundary(previous: char, next: char) -> bool {
    (in_ranges(previous, &CJK_RANGES) || in_ranges(next, &CJK_RANGES))
        && !CJK_NO_BREAK_BEFORE.contains(next)
        && !CJK_NO_BREAK_AFTER.contains(previous)
}

fn width(text: &str) -> usize {
    text.chars()
        .map(|c| if in_ranges(c, &WIDE_RANGES) { 2 } else { 1 })
        .sum()
}

fn starts_new_word(previous: &Token, token: &Token) -> bool {
    let last = previous.text.chars().last();
    let first = token.text.chars().next();
    let boundary = last
        .zip(first)
        .is_some_and(|(last, first)| is_cjk_boundary(last, first));
    first.is_some_and(char::is_whitespace)
        || last.is_some_and(char::is_whitespace)
        || token.speaker != previous.speaker
        || boundary
}

fn word_of(group: &[&Token]) -> Word {
    Word {
        text: group.iter().map(|token| token.text.as_str()).collect(),
        start_ms: group.iter().find_map(|token| token.start_ms),
        end_ms: group.iter().rev().find_map(|token| token.end_ms),
        speaker: group.first().and_then(|token| token.speaker.clone()),
    }
}

fn merge_into_words(tokens: &[Token]) -> Vec<Word> {
    let mut groups: Vec<Vec<&Token>> = Vec::new();
    let mut previous: Option<&Token> = None;
    for token in tokens.iter().filter(|token| !token.text.is_empty()) {
        match (previous, groups.last_mut()) {
            (Some(before), Some(group)) if !starts_new_word(before, token) => group.push(token),
            _ => groups.push(vec![token]),
        }
        previous = Some(token);
    }
    groups.iter().map(|group| word_of(group)).collect()
}

fn cue_start(words: &[Word]) -> Option<i64> {
    words.iter().find_map(|word| word.start_ms)
}

fn cue_end(words: &[Word]) -> Option<i64> {
    words
        .iter()
        .rev()
        .find_map(|word| word.end_ms)
        .or_else(|| cue_start(words))
}

fn cue_text(words: &[Word]) -> String {
    words
        .iter()
        .map(|word| word.text.as_str())
        .collect::<String>()
        .trim()
        .to_owned()
}

fn should_break(cue: &[Word], word: &Word) -> bool {
    let speaker_changed = word.speaker.is_some()
        && cue
            .iter()
            .any(|inside| inside.speaker.is_some() && inside.speaker != word.speaker);
    let gap_exceeded = matches!(
        (word.start_ms, cue_end(cue)),
        (Some(start), Some(end)) if start - end >= CUE_GAP_MS
    );
    let chars_exceeded = width(&cue_text(cue)) + width(&word.text) > CUE_MAX_CHARS;
    let duration_exceeded = matches!(
        (word.end_ms.or(word.start_ms), cue_start(cue)),
        (Some(end), Some(start)) if end - start > CUE_MAX_DURATION_MS
    );
    speaker_changed || gap_exceeded || chars_exceeded || duration_exceeded
}

fn ends_sentence(word: &Word) -> bool {
    word.text
        .trim_end()
        .chars()
        .last()
        .is_some_and(|last| SENTENCE_END.contains(&last))
}

fn group_into_cues(words: Vec<Word>) -> Vec<Vec<Word>> {
    let mut cues: Vec<Vec<Word>> = Vec::new();
    for word in words {
        let breaks = cues
            .last()
            .is_none_or(|cue| cue.last().is_some_and(ends_sentence) || should_break(cue, &word));
        match cues.last_mut() {
            Some(cue) if !breaks => cue.push(word),
            _ => cues.push(vec![word]),
        }
    }
    cues
}

fn cue_of(words: &[Word]) -> Option<Cue> {
    let text = cue_text(words);
    let start_ms = cue_start(words)?;
    if text.is_empty() {
        return None;
    }
    Some(Cue {
        start_ms,
        end_ms: cue_end(words).unwrap_or(start_ms),
        text,
    })
}

fn cues(tokens: &[Token]) -> Vec<Cue> {
    group_into_cues(merge_into_words(tokens))
        .iter()
        .filter_map(|words| cue_of(words))
        .collect()
}

fn timestamp(total_ms: i64, separator: char) -> String {
    let clamped = total_ms.max(0);
    let (hours, rest) = (clamped / 3_600_000, clamped % 3_600_000);
    let (minutes, rest) = (rest / 60_000, rest % 60_000);
    let (seconds, millis) = (rest / 1000, rest % 1000);
    format!("{hours:02}:{minutes:02}:{seconds:02}{separator}{millis:03}")
}

/// The tokens as an SRT document; empty when no token carries a timestamp.
pub(super) fn srt(tokens: &[Token]) -> String {
    let lines: Vec<String> = cues(tokens)
        .iter()
        .enumerate()
        .flat_map(|(index, cue)| {
            [
                (index + 1).to_string(),
                format!(
                    "{} --> {}",
                    timestamp(cue.start_ms, ','),
                    timestamp(cue.end_ms, ',')
                ),
                cue.text.clone(),
                String::new(),
            ]
        })
        .collect();
    lines.join("\n")
}

/// The tokens as a WebVTT document; the header is written even without a cue.
pub(super) fn vtt(tokens: &[Token]) -> String {
    let lines: Vec<String> = cues(tokens)
        .iter()
        .flat_map(|cue| {
            [
                format!(
                    "{} --> {}",
                    timestamp(cue.start_ms, '.'),
                    timestamp(cue.end_ms, '.')
                ),
                cue.text.clone(),
                String::new(),
            ]
        })
        .collect();
    ["WEBVTT".to_owned(), String::new()]
        .into_iter()
        .chain(lines)
        .collect::<Vec<_>>()
        .join("\n")
}
