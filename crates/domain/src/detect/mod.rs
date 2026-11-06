//! Shared content detectors (§8.19.8, §8.20.10, §8.20.11): one implementation serves
//! logging redaction, `hide-secrets` and `litellm_content_filter`.
//!
//! Every scan runs over a normalized copy of the input (NFKC, case folding where asked, zero
//! width and combining characters removed) so look-alike encodings cannot split a match, and
//! every finding range is mapped back to byte offsets in the original text.

pub mod code;
pub mod pii;
pub mod secrets;
pub mod words;

use std::borrow::Cow;
use std::ops::Range;

use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::is_combining_mark;

pub const REDACTED: &str = "[REDACTED]";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding<K> {
    pub kind: K,
    pub range: Range<usize>,
}

/// Characters that render as nothing or only steer layout, so they can only be used to break
/// up a token: the whole Unicode `Cf` (format) category, plus the Hangul and Khmer
/// filler code points that are `Lo` or `Mn` but invisible.
fn is_invisible(c: char) -> bool {
    matches!(
        c,
        '\u{00AD}'
            | '\u{034F}'
            | '\u{0600}'..='\u{0605}'
            | '\u{061C}'
            | '\u{06DD}'
            | '\u{070F}'
            | '\u{0890}'..='\u{0891}'
            | '\u{08E2}'
            | '\u{115F}'..='\u{1160}'
            | '\u{17B4}'..='\u{17B5}'
            | '\u{180E}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{206F}'
            | '\u{3164}'
            | '\u{FE00}'..='\u{FE0F}'
            | '\u{FEFF}'
            | '\u{FFA0}'
            | '\u{FFF9}'..='\u{FFFB}'
            | '\u{110BD}'
            | '\u{110CD}'
            | '\u{13430}'..='\u{1343F}'
            | '\u{1BCA0}'..='\u{1BCA3}'
            | '\u{1D173}'..='\u{1D17A}'
            | '\u{E0000}'..='\u{E007F}'
            | '\u{E0100}'..='\u{E01EF}'
    )
}

struct OffsetMap {
    starts: Vec<usize>,
    ends: Vec<usize>,
}

pub(crate) struct Normalized<'a> {
    pub(crate) text: Cow<'a, str>,
    map: Option<OffsetMap>,
}

impl<'a> Normalized<'a> {
    pub(crate) fn new(text: &'a str, fold_case: bool) -> Normalized<'a> {
        if text.is_ascii() {
            let text = if fold_case {
                Cow::Owned(text.to_ascii_lowercase())
            } else {
                Cow::Borrowed(text)
            };
            return Normalized { text, map: None };
        }
        let mut out = String::with_capacity(text.len());
        let mut map = OffsetMap {
            starts: Vec::with_capacity(text.len()),
            ends: Vec::with_capacity(text.len()),
        };
        let mut emit = |c: char, offset: usize, end: usize| {
            if is_combining_mark(c) || is_invisible(c) {
                return;
            }
            out.push(c);
            for _ in 0..c.len_utf8() {
                map.starts.push(offset);
                map.ends.push(end);
            }
        };
        for (offset, original) in text.char_indices() {
            let end = offset + original.len_utf8();
            for c in std::iter::once(original).nfkc() {
                if fold_case {
                    c.to_lowercase().for_each(|l| emit(l, offset, end));
                } else {
                    emit(c, offset, end);
                }
            }
        }
        Normalized {
            text: Cow::Owned(out),
            map: Some(map),
        }
    }

    /// Maps a byte range of the normalized text to the original text.
    pub(crate) fn original(&self, range: Range<usize>) -> Range<usize> {
        let Some(map) = &self.map else {
            return range;
        };
        let last = map.ends.last().copied().unwrap_or(0);
        let start = map.starts.get(range.start).copied().unwrap_or(last);
        let end = range
            .end
            .checked_sub(1)
            .and_then(|i| map.ends.get(i))
            .copied()
            .unwrap_or(start);
        start..end.max(start)
    }
}

/// Sorts findings by position and drops a finding only when an earlier one already covers it
/// entirely; of two findings with the same span the one reported first wins. Partially
/// overlapping findings are both kept so that [`mask`] covers their union.
pub(crate) fn resolve<K>(mut findings: Vec<Finding<K>>) -> Vec<Finding<K>> {
    findings.sort_by_key(|f| (f.range.start, std::cmp::Reverse(f.range.end)));
    let mut kept: Vec<Finding<K>> = Vec::with_capacity(findings.len());
    let mut covered = 0;
    for f in findings {
        if f.range.end > covered || kept.is_empty() {
            covered = covered.max(f.range.end);
            kept.push(f);
        }
    }
    kept
}

/// Replaces every finding with [`REDACTED`]. A range that is not a valid slice of `text`
/// cannot be masked precisely, so the whole text is redacted instead.
pub fn mask<K>(text: &str, findings: &[Finding<K>]) -> String {
    let mut ranges: Vec<Range<usize>> = findings
        .iter()
        .map(|f| f.range.clone())
        .filter(|r| r.start < r.end)
        .collect();
    ranges.sort_by_key(|r| (r.start, r.end));
    let mut merged: Vec<Range<usize>> = Vec::with_capacity(ranges.len());
    for r in ranges {
        match merged.last_mut() {
            Some(last) if r.start <= last.end => last.end = last.end.max(r.end),
            _ => merged.push(r),
        }
    }
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0;
    for r in merged {
        let (Some(gap), Some(_)) = (text.get(cursor..r.start), text.get(r.start..r.end)) else {
            return REDACTED.to_owned();
        };
        out.push_str(gap);
        out.push_str(REDACTED);
        cursor = r.end;
    }
    match text.get(cursor..) {
        Some(tail) => out.push_str(tail),
        None => return REDACTED.to_owned(),
    }
    out
}

/// Shannon entropy of the bytes of `s`, in bits per byte.
pub(crate) fn shannon_entropy(s: &str) -> f64 {
    let mut counts = std::collections::HashMap::<u8, u32>::new();
    for b in s.bytes() {
        *counts.entry(b).or_default() += 1;
    }
    let total = f64::from(u32::try_from(s.len()).unwrap_or(u32::MAX));
    counts
        .values()
        .map(|c| {
            let p = f64::from(*c) / total;
            -p * p.log2()
        })
        .sum()
}
