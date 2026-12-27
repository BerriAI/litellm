//! Error text scrubbing: prompt bodies echoed in provider errors, client IP addresses, and the raw
//! model name a request asked for when the row stores a placeholder model.

use std::sync::LazyLock;

use fancy_regex::{Captures, Regex as FancyRegex};
use litellm_python_compat::{Value, json, repr};
use regex::Regex;

use crate::privacy::{
    PROMPT_BEARING_PROVIDER_ERROR_KEYS, REDACTED, TRUNCATED_FIELD, TRUNCATION_NOTE,
};
use crate::py::{char_len, slice};

pub(crate) const UNKNOWN_MODEL: &str = "unknown-model";
const IP_ADDRESS_CHARACTERS: &str = "0123456789abcdefABCDEF.:";
const MAX_IP_ADDRESS_LENGTH: usize = 45;

static PROMPT_KEY: LazyLock<Regex> = LazyLock::new(|| {
    let mut keys = PROMPT_BEARING_PROVIDER_ERROR_KEYS.to_vec();
    keys.sort_unstable();
    let keys = keys.join("|");
    Regex::new(&format!(
        r#"\\+["'](?i:{keys})\\+["'][\s\x1C-\x1F]*:[\s\x1C-\x1F]*|["'](?i:{keys})["'][\s\x1C-\x1F]*:[\s\x1C-\x1F]*|\b(?i:contents?|input_value)[\s\x1C-\x1F]*=[\s\x1C-\x1F]*"#
    ))
    .expect("prompt key pattern compiles")
});
static LITELLM_ADDED_LINE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"\n\nLiteLLM: model group '",
        r"|\n\n(?:The above exception was the direct cause of the following exception",
        r"|During handling of the above exception, another exception occurred):\n",
    ))
    .expect("litellm added line pattern compiles")
});
static TRUNCATED_DETAIL_NOTE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"\A\.\.\. \[truncated \d+ characters\]",
        r"(?: Fallback to [^ ,\n]+(?:, [^ ,\n]+)* was skipped because (?:the caller is not authorized to call (?:it|them)",
        r"|the caller is over budget for (?:it|them)|the caller is over its per-model rate limit for (?:it|them)",
        r"|(?:it|they) cannot serve this call type)\.)*\z",
    ))
    .expect("truncated detail note pattern compiles")
});
static TRUNCATION_MARKER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"\.\.\. \({} skipped \d+ chars\. {}\) \.\.\.",
        regex::escape(TRUNCATED_FIELD),
        regex::escape(TRUNCATION_NOTE)
    ))
    .expect("truncation marker compiles")
});
static LONG_HEX_GROUP: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[0-9A-Fa-f]{5,}").expect("hex group pattern compiles"));
static IPV4_ADDRESS: LazyLock<FancyRegex> = LazyLock::new(|| {
    FancyRegex::new(r"(?<![0-9A-Za-z])(?:\d{1,3}\.){3}\d{1,3}(?![0-9A-Za-z])")
        .expect("ipv4 pattern compiles")
});
static IPV6_ADDRESS_CANDIDATE: LazyLock<FancyRegex> = LazyLock::new(|| {
    FancyRegex::new(
        r"(?:(?<![0-9A-Za-z:])|(?<=\w:))(?:[0-9A-Fa-f]{0,4}:){2,9}[0-9A-Fa-f]{0,4}(?![0-9A-Za-z:])",
    )
    .expect("ipv6 pattern compiles")
});

#[derive(Clone, Copy)]
struct Quoting {
    run: usize,
    quote: u8,
}

struct PromptValue {
    end: usize,
    quoting: Quoting,
}

fn backslash_run(text: &[u8], from: usize) -> usize {
    text[from..]
        .iter()
        .take_while(|&&byte| byte == b'\\')
        .count()
}

fn followed_by_word(text: &[u8], at: usize) -> bool {
    text.get(at)
        .is_some_and(|&byte| byte.is_ascii_alphanumeric() || byte == b'_')
}

fn string_end(text: &[u8], from: usize, quoting: Quoting) -> Option<usize> {
    let period = 2 * (quoting.run + 1).next_power_of_two();
    let mut index = from;
    let mut crossed_line = false;
    loop {
        let after = index + backslash_run(text, index);
        let run = (after - index) % period;
        index = match *text.get(after)? {
            byte if byte != quoting.quote => {
                crossed_line |= matches!(byte, b'\n' | b'\r');
                after + 1
            }
            _ if run == 0 && quoting.run == 0 && followed_by_word(text, after + 1) => after + 1,
            _ if quoting.run == 0 && after > index && !value_continues(text, after + 1) => {
                after + 1
            }
            _ if run == quoting.run => return closed_string_end(text, after + 1, crossed_line),
            _ if run == quoting.run + period / 2 => after + 1,
            _ => return None,
        };
    }
}

fn skip_blanks(text: &[u8], at: usize) -> usize {
    at + text[at..]
        .iter()
        .take_while(|&&byte| matches!(byte, b' ' | b'\t' | b'\n' | b'\r'))
        .count()
}

fn value_continues(text: &[u8], at: usize) -> bool {
    let mut index = skip_blanks(text, at);
    loop {
        match text.get(index) {
            Some(b'}' | b']' | b')') => index = skip_blanks(text, index + 1),
            Some(b',') => {
                return matches!(text.get(skip_blanks(text, index + 1)), Some(b'"' | b'\''));
            }
            None => return true,
            Some(_) => return false,
        }
    }
}

fn closed_string_end(text: &[u8], end: usize, crossed_line: bool) -> Option<usize> {
    (!crossed_line || !followed_by_word(text, end)).then_some(end)
}

fn token_end(text: &[u8], index: usize, quoting: Quoting) -> Option<usize> {
    if quoting.run == 0 {
        return match text[index] {
            quote @ (b'"' | b'\'') => string_end(text, index + 1, Quoting { run: 0, quote }),
            _ => Some(index + 1),
        };
    }
    let after = index + backslash_run(text, index);
    match *text.get(after)? {
        b'\n' | b'\r' => None,
        byte if byte != quoting.quote => Some(after + 1),
        _ if after - index == quoting.run => string_end(text, after + 1, quoting),
        _ => None,
    }
}

fn bracket_end(text: &[u8], start: usize, opening: u8, quoting: Quoting) -> Option<usize> {
    let closing = if opening == b'[' { b']' } else { b'}' };
    let mut depth = 0usize;
    let mut index = start;
    while let Some(&byte) = text.get(index) {
        index = match byte {
            _ if byte == opening => {
                depth += 1;
                index + 1
            }
            _ if byte == closing && depth > 1 => {
                depth -= 1;
                index + 1
            }
            _ if byte == closing => return Some(index + 1),
            _ => token_end(text, index, quoting)?,
        };
    }
    None
}

const TRUNCATED_DETAIL_NOTE_LEAD: &str = "... [truncated ";

fn next_added_line(added_lines: &[usize], position: usize, text_end: usize) -> usize {
    let index = added_lines.partition_point(|&start| start < position);
    added_lines.get(index).copied().unwrap_or(text_end)
}

/// Where the next key that follows an added line starts, else the end of the text.
fn later_key_start(text: &str, first_added_line: usize) -> usize {
    PROMPT_KEY
        .find_at(text, first_added_line)
        .map_or(text.len(), |key| key.start())
}

/// Where a value that never closes stops: the last added line before the next key that follows an
/// added line.
fn cut_off_limit(text: &str, start: usize, added_lines: &[usize]) -> usize {
    let first = next_added_line(added_lines, start, text.len());
    if first == text.len() {
        return first;
    }
    let bound = later_key_start(text, first);
    let index = added_lines.partition_point(|&line| line <= bound);
    added_lines[index - 1]
}

fn cut_off_end(text: &str, start: usize, added_lines: &[usize]) -> usize {
    let limit = cut_off_limit(text, start, added_lines);
    text[start..limit]
        .rmatch_indices(TRUNCATED_DETAIL_NOTE_LEAD)
        .map(|(offset, _)| start + offset)
        .find(|&lead| TRUNCATED_DETAIL_NOTE.is_match(&text[lead..limit]))
        .unwrap_or(limit)
}

fn structure_follows(text: &[u8], end: usize, added_lines: &[usize]) -> bool {
    value_continues(&text[..next_added_line(added_lines, end, text.len())], end)
}

/// The end of a quoted value. An added line only ends the value when no quote closes it: a prompt
/// can hold that line itself, so a closing quote past it, before any later key, still ends it when it
/// is backslash-escaped like the opening one or the enclosing structure follows it.
fn prompt_string_end(
    text: &str,
    from: usize,
    quoting: Quoting,
    added_lines: &[usize],
) -> Option<usize> {
    let bytes = text.as_bytes();
    let first = next_added_line(added_lines, from, text.len());
    let within = string_end(&bytes[..first], from, quoting);
    if within.is_some() || first == text.len() {
        return within;
    }
    let bound = later_key_start(text, first);
    let mut position = from;
    while let Some(end) = string_end(bytes, position, quoting).filter(|&end| end <= bound) {
        if quoting.run > 0 || structure_follows(bytes, end, added_lines) {
            return Some(end);
        }
        position = end;
    }
    None
}

fn closed_bracket_end(
    text: &[u8],
    start: usize,
    opening: u8,
    quoting: Quoting,
    added_lines: &[usize],
) -> Option<usize> {
    let first = next_added_line(added_lines, start, text.len());
    let within = bracket_end(&text[..first], start, opening, quoting);
    if within.is_some() || first == text.len() {
        return within;
    }
    bracket_end(text, start, opening, quoting)
        .filter(|&end| structure_follows(text, end, added_lines))
}

fn key_quoting(key: &[u8]) -> Option<Quoting> {
    let run = backslash_run(key, 0);
    let name_and_closing = &key[run + 1..];
    let closing_run = name_and_closing
        .iter()
        .position(|&byte| byte == b'\\')
        .map_or(0, |at| backslash_run(name_and_closing, at));
    (closing_run == run).then(|| Quoting {
        run,
        quote: key[run],
    })
}

fn prompt_value(
    text: &str,
    key_start: usize,
    start: usize,
    added_lines: &[usize],
) -> Option<PromptValue> {
    let bytes = text.as_bytes();
    let key = key_quoting(&bytes[key_start..start])?;
    let value_run = backslash_run(bytes, start);
    let (end, quoting) = match *bytes.get(start + value_run)? {
        quote @ (b'"' | b'\'') if value_run >= key.run => {
            let quoting = Quoting {
                run: value_run,
                quote,
            };
            let end = prompt_string_end(text, start + value_run + 1, quoting, added_lines);
            (end, quoting)
        }
        opening @ (b'[' | b'{') if value_run == 0 => (
            closed_bracket_end(bytes, start, opening, key, added_lines),
            key,
        ),
        _ => return None,
    };
    Some(PromptValue {
        end: end.unwrap_or_else(|| cut_off_end(text, start, added_lines)),
        quoting,
    })
}

fn redaction(quoting: Quoting) -> String {
    if quoting.run == 0 {
        return format!("\"{REDACTED}\"");
    }
    let escaped_quote = format!("{}{}", "\\".repeat(quoting.run), char::from(quoting.quote));
    format!("{escaped_quote}{REDACTED}{escaped_quote}")
}

/// `redact_prompt_leaks_in_error_string(text)`: error text, or a string inside a provider error's
/// fields such as a raw upstream body, with the value after every prompt-bearing key (any case,
/// quoted or backslash-escaped at any depth) and after `input_value=` or `content=` redacted in place.
/// A quoted value runs to its closing quote, and a quote followed by a letter, digit or underscore
/// only closes a backslash-escaped value on its own line. A line LiteLLM or Python added (the router's
/// `LiteLLM: model group` line, a chained traceback's separator) does not end a value that closes
/// past it before any later key, since a prompt can hold that line itself. A value that never closes
/// was cut off, so it runs to the last such line before the next key that follows one, else to the end
/// of the text, stopping at the router's truncation note when only the router's skipped-fallback
/// sentences sit between that note and that point.
pub(crate) fn redact_prompt_leaks_in_error_string(text: &str) -> String {
    let added_lines: Vec<usize> = LITELLM_ADDED_LINE
        .find_iter(text)
        .map(|added| added.start())
        .collect();
    let mut out = String::with_capacity(text.len());
    let mut position = 0;
    while let Some(key) = PROMPT_KEY.find_at(text, position) {
        out.push_str(&text[position..key.end()]);
        let Some(value) = prompt_value(text, key.start(), key.end(), &added_lines) else {
            position = key.end();
            continue;
        };
        out.push_str(&redaction(value.quoting));
        position = value.end;
    }
    out.push_str(&text[position..]);
    out
}

fn ipv6_address(text: &str) -> bool {
    !text.is_empty() && text.parse::<std::net::Ipv6Addr>().is_ok()
}

fn rpartition_head(text: &str) -> &str {
    text.rsplit_once(':').map_or("", |(head, _)| head)
}

fn masked_ipv6_address(captures: &Captures<'_, str>) -> String {
    let candidate = captures.get(0).map_or("", |found| found.as_str());
    let unlabelled = candidate.split_once(':').map_or("", |(_, rest)| rest);
    let addresses = [
        candidate,
        rpartition_head(candidate),
        unlabelled,
        rpartition_head(unlabelled),
    ];
    if addresses.iter().any(|address| ipv6_address(address)) {
        REDACTED.to_owned()
    } else {
        candidate.to_owned()
    }
}

fn without_ip_addresses(text: &str) -> String {
    let without_ipv4 = IPV4_ADDRESS.replace_all(text, REDACTED);
    IPV6_ADDRESS_CANDIDATE
        .replace_all(&without_ipv4, |captures: &Captures<'_, str>| {
            masked_ipv6_address(captures)
        })
        .into_owned()
}

fn is_ip_address_piece(piece: &str) -> bool {
    piece
        .chars()
        .any(|character| character.is_ascii_digit() || character == ':')
}

fn is_ip_character(character: char) -> bool {
    IP_ADDRESS_CHARACTERS.contains(character)
}

fn without_ip_piece_before_cut(text: &str) -> String {
    let run = &text[text.trim_end_matches(is_ip_character).len()..];
    let last_long = LONG_HEX_GROUP
        .find_iter(run)
        .last()
        .map_or(0, |found| found.end());
    let after_long = &run[last_long..];
    let bounded = &after_long[after_long.len().saturating_sub(MAX_IP_ADDRESS_LENGTH)..];
    let piece = bounded.trim_start_matches(['.', ':']);
    if is_ip_address_piece(piece) {
        format!("{}{REDACTED}", &text[..text.len() - piece.len()])
    } else {
        text.to_owned()
    }
}

fn without_ip_piece_after_cut(text: &str) -> String {
    let run = &text[..text.len() - text.trim_start_matches(is_ip_character).len()];
    let first_long = LONG_HEX_GROUP
        .find(run)
        .map_or(run.len(), |found| found.start());
    let before_long = &run[..first_long];
    let bounded = &before_long[..before_long.len().min(MAX_IP_ADDRESS_LENGTH)];
    let piece = bounded.trim_end_matches(['.', ':']);
    if is_ip_address_piece(piece) {
        format!("{REDACTED}{}", &text[piece.len()..])
    } else {
        text.to_owned()
    }
}

pub(crate) fn masked_ip_text(text: &str) -> String {
    let masked = without_ip_addresses(text);
    let mut parts: Vec<&str> = Vec::new();
    let mut last = 0;
    for marker in TRUNCATION_MARKER.find_iter(&masked) {
        parts.push(&masked[last..marker.start()]);
        parts.push(marker.as_str());
        last = marker.end();
    }
    parts.push(&masked[last..]);
    let final_index = parts.len() - 1;
    parts
        .iter()
        .enumerate()
        .map(|(index, part)| {
            if index % 2 == 1 {
                return (*part).to_owned();
            }
            let after = if index > 0 {
                without_ip_piece_after_cut(part)
            } else {
                (*part).to_owned()
            };
            if index < final_index {
                without_ip_piece_before_cut(&after)
            } else {
                after
            }
        })
        .collect()
}

pub(crate) fn raw_model_spellings(raw_model: &str) -> Vec<String> {
    let model = Value::Str(raw_model.to_owned());
    let repr_text = repr::repr(&model);
    let json_text = json::dumps(&model).unwrap_or_default();
    let mut spellings: Vec<String> = Vec::new();
    for spelling in [
        raw_model.to_owned(),
        slice(&repr_text, Some(1), Some(-1)),
        slice(&json_text, Some(1), Some(-1)),
    ] {
        if !spellings.contains(&spelling) {
            spellings.push(spelling);
        }
    }
    spellings
}

fn overlap_at_end(text: &str, spelling: &str) -> usize {
    let spelling_chars: Vec<char> = spelling.chars().collect();
    let longest = char_len(text).min(spelling_chars.len().saturating_sub(1));
    (1..=longest)
        .rev()
        .find(|length| text.ends_with(&spelling_chars[..*length].iter().collect::<String>()))
        .unwrap_or(0)
}

fn overlap_at_start(text: &str, spelling: &str) -> usize {
    let spelling_chars: Vec<char> = spelling.chars().collect();
    let longest = char_len(text).min(spelling_chars.len().saturating_sub(1));
    (1..=longest)
        .rev()
        .find(|length| {
            text.starts_with(
                &spelling_chars[spelling_chars.len() - length..]
                    .iter()
                    .collect::<String>(),
            )
        })
        .unwrap_or(0)
}

fn scrub_raw_model_split_by_truncation(text: &str, spellings: &[String]) -> String {
    let Some(marker) = TRUNCATION_MARKER.find(text) else {
        return text.to_owned();
    };
    let head = &text[..marker.start()];
    let tail = &text[marker.end()..];
    let head_cut = spellings
        .iter()
        .map(|spelling| overlap_at_end(head, spelling))
        .max()
        .unwrap_or(0);
    let tail_cut = spellings
        .iter()
        .map(|spelling| overlap_at_start(tail, spelling))
        .max()
        .unwrap_or(0);
    let head_length = char_len(head) as i64;
    format!(
        "{}{}{}{}{}",
        slice(head, None, Some(head_length - head_cut as i64)),
        if head_cut > 0 { UNKNOWN_MODEL } else { "" },
        marker.as_str(),
        if tail_cut > 0 { UNKNOWN_MODEL } else { "" },
        slice(tail, Some(tail_cut as i64), None),
    )
}

pub(crate) fn scrub_raw_model_from_error_text(text: &str, spellings: &[String]) -> String {
    let whole_occurrences_scrubbed = spellings
        .iter()
        .fold(text.to_owned(), |scrubbed, spelling| {
            scrubbed.replace(spelling.as_str(), UNKNOWN_MODEL)
        });
    scrub_raw_model_split_by_truncation(&whole_occurrences_scrubbed, spellings)
}

#[cfg(test)]
mod tests {
    use litellm_python_compat::Value;
    use rstest::rstest;

    use super::{
        masked_ip_text, redact_prompt_leaks_in_error_string, scrub_raw_model_from_error_text,
    };
    use crate::test_support::{argument, case, field, helper_records};

    fn text(value: &Value) -> &str {
        match value {
            Value::Str(text) => text,
            other => panic!("{other:?} is not text"),
        }
    }

    fn spellings(value: &Value) -> Vec<String> {
        match value {
            Value::List(items) => items.iter().map(|item| text(item).to_owned()).collect(),
            other => panic!("{other:?} is not a list"),
        }
    }

    #[rstest]
    #[case::every_prompt_key_in_any_case(
        r#"Error code: 400 - {"Input": "a", "CONTENTS": [{"parts": ["b"]}], 'system': 'c', "Flagged_Input": "d", "model": "m"}"#,
        r#"Error code: 400 - {"Input": "REDACTED_BY_LITELM", "CONTENTS": "REDACTED_BY_LITELM", 'system': "REDACTED_BY_LITELM", "Flagged_Input": "REDACTED_BY_LITELM", "model": "m"}"#
    )]
    #[case::enum_values_named_like_keys(
        "Input should be <Roles.system: 'system'>, <Roles.user: 'user'> or <Roles.assistant: 'assistant'>",
        "Input should be <Roles.system: 'system'>, <Roles.user: 'user'> or <Roles.assistant: 'assistant'>"
    )]
    #[case::escaped_json_body_inside_error_text(
        r#"{"error": "upstream said {\"input\": \"secret\", \"messages\": [{\"content\": \"a ] \\\" {\"}], \'system\': \'s\', \"model\": \"m\"}"}"#,
        r#"{"error": "upstream said {\"input\": \"REDACTED_BY_LITELM\", \"messages\": \"REDACTED_BY_LITELM\", \'system\': \'REDACTED_BY_LITELM\', \"model\": \"m\"}"}"#
    )]
    #[case::input_value_in_any_case(
        "1 validation error, INPUT_VALUE='secret', xinput_value='kept'",
        "1 validation error, INPUT_VALUE=\"REDACTED_BY_LITELM\", xinput_value='kept'"
    )]
    #[case::escaped_key_text_holding_a_quote_and_colon(
        r#"{"error": "{\"input\\\": \": \"v\"}"}"#,
        r#"{"error": "{\"input\\\": \": \"v\"}"}"#
    )]
    #[case::escaped_value_after_a_plain_key(
        r#"upstream said "input": \"secret\""#,
        r#"upstream said "input": \"REDACTED_BY_LITELM\""#
    )]
    #[case::json_body_escaped_once(
        r#"{"error": "{\"messages\": [{\"role\": \"user\", \"content\": \"secret \\\"quoted\\\" ] \\\\\\\" prompt ending in \\\\\"}], \"Input\": \"secret\", \"model\": \"m\"}"}"#,
        r#"{"error": "{\"messages\": \"REDACTED_BY_LITELM\", \"Input\": \"REDACTED_BY_LITELM\", \"model\": \"m\"}"}"#
    )]
    #[case::json_body_escaped_twice(
        r#"{"error": "{\"error\": \"{\\\"messages\\\": [{\\\"role\\\": \\\"user\\\", \\\"content\\\": \\\"secret \\\\\\\"quoted\\\\\\\" ] \\\\\\\\\\\\\\\" prompt ending in \\\\\\\\\\\"}], \\\"Input\\\": \\\"secret\\\", \\\"model\\\": \\\"m\\\"}\"}"}"#,
        r#"{"error": "{\"error\": \"{\\\"messages\\\": \\\"REDACTED_BY_LITELM\\\", \\\"Input\\\": \\\"REDACTED_BY_LITELM\\\", \\\"model\\\": \\\"m\\\"}\"}"}"#
    )]
    #[case::json_body_escaped_three_times(
        r#"{"error": "{\"error\": \"{\\\"error\\\": \\\"{\\\\\\\"messages\\\\\\\": [{\\\\\\\"role\\\\\\\": \\\\\\\"user\\\\\\\", \\\\\\\"content\\\\\\\": \\\\\\\"secret \\\\\\\\\\\\\\\"quoted\\\\\\\\\\\\\\\" ] \\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\" prompt ending in \\\\\\\\\\\\\\\\\\\\\\\"}], \\\\\\\"Input\\\\\\\": \\\\\\\"secret\\\\\\\", \\\\\\\"model\\\\\\\": \\\\\\\"m\\\\\\\"}\\\"}\"}"}"#,
        r#"{"error": "{\"error\": \"{\\\"error\\\": \\\"{\\\\\\\"messages\\\\\\\": \\\\\\\"REDACTED_BY_LITELM\\\\\\\", \\\\\\\"Input\\\\\\\": \\\\\\\"REDACTED_BY_LITELM\\\\\\\", \\\\\\\"model\\\\\\\": \\\\\\\"m\\\\\\\"}\\\"}\"}"}"#
    )]
    #[case::python_repr_of_an_escaped_json_body(
        r#"{'raw': '{"error": "{\\"messages\\": [{\\"role\\": \\"user\\", \\"content\\": \\"secret \\\\\\"quoted\\\\\\" ] \\\\\\\\\\\\\\" prompt ending in \\\\\\\\\\"}], \\"Input\\": \\"secret\\", \\"model\\": \\"m\\"}"}'}"#,
        r#"{'raw': '{"error": "{\\"messages\\": \\"REDACTED_BY_LITELM\\", \\"Input\\": \\"REDACTED_BY_LITELM\\", \\"model\\": \\"m\\"}"}'}"#
    )]
    #[case::repr_string_holding_an_apostrophe(
        "{'input': 'don't leak this', 'x': 1}",
        "{'input': \"REDACTED_BY_LITELM\", 'x': 1}"
    )]
    #[case::control_character_before_the_colon(
        "{\"input\"\x1c: \"secret prompt\"}",
        "{\"input\"\x1c: \"REDACTED_BY_LITELM\"}"
    )]
    #[case::python_repr_of_a_json_body_whose_prompt_holds_json(
        r#"Error code: 422 - {'error': {'metadata': {'raw': '{"detail": [{"input": "Return JSON like {\\"k\\": \\"v\\"} secret tail"}]}'}}}"#,
        r#"Error code: 422 - {'error': {'metadata': {'raw': '{"detail": [{"input": "REDACTED_BY_LITELM"}]}'}}}"#
    )]
    #[case::python_repr_of_a_json_body_whose_prompt_holds_a_quote(
        r#"Error code: 422 - {'error': {'metadata': {'raw': '{"detail": [{"input": "My TV is 55\\" wide, what fits? secret"}]}'}}}"#,
        r#"Error code: 422 - {'error': {'metadata': {'raw': '{"detail": [{"input": "REDACTED_BY_LITELM"}]}'}}}"#
    )]
    #[case::python_repr_of_a_json_body_whose_prompt_holds_json_objects_and_a_comma(
        r#"{'raw': '{"input": "data {\\"a\\": \\"b\\"}, {\\"c\\": \\"secret\\"}", "model": "m"}'}"#,
        r#"{'raw': '{"input": "REDACTED_BY_LITELM", "model": "m"}'}"#
    )]
    #[case::top_level_value_ending_in_a_backslash_before_another_key(
        r#"{"input": "secret prompt ending in \\", "Messages": ["secret"], "model": "m"}"#,
        r#"{"input": "REDACTED_BY_LITELM", "Messages": "REDACTED_BY_LITELM", "model": "m"}"#
    )]
    fn redacts_the_value_after_every_prompt_key(#[case] text: &str, #[case] redacted: &str) {
        assert_eq!(redact_prompt_leaks_in_error_string(text), redacted);
    }

    #[rstest]
    #[case::string_before_the_router_line(
        "{\"input\": \"secret prompt cut\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted.",
        "{\"input\": \"REDACTED_BY_LITELM\"\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted."
    )]
    #[case::escaped_string_before_the_router_line(
        "{\"error\": \"{\\\"input\\\": \\\"secret prompt cut\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted.",
        "{\"error\": \"{\\\"input\\\": \\\"REDACTED_BY_LITELM\\\"\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted."
    )]
    #[case::multi_line_repr_string_before_the_router_line(
        "{'system': 'line one secret\r\nline two secret's end\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted.",
        "{'system': \"REDACTED_BY_LITELM\"\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted."
    )]
    #[case::array_cut_inside_a_multi_line_string(
        "{\"messages\": [{\"role\": \"user\", \"content\": \"line one secret\nline two secret\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted.",
        "{\"messages\": \"REDACTED_BY_LITELM\"\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted."
    )]
    #[case::escaped_array_cut_between_items(
        "{\"error\": \"{\\\"messages\\\": [{\\\"content\\\": \\\"secret prompt\\\"},\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted.",
        "{\"error\": \"{\\\"messages\\\": \\\"REDACTED_BY_LITELM\\\"\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted."
    )]
    #[case::multi_line_string_with_no_litellm_line_runs_to_the_end(
        "{\"input\": \"line one secret\nline two secret",
        "{\"input\": \"REDACTED_BY_LITELM\""
    )]
    #[case::pretty_printed_array_cut_between_items_runs_to_the_end(
        "{\"messages\": [\n  {\"content\": \"secret prompt\"},\n  {\"content\": \"secret prompt\"",
        "{\"messages\": \"REDACTED_BY_LITELM\""
    )]
    #[case::string_before_a_chained_traceback(
        "{\"input\": \"secret prompt cut\nsecond line secret\n\nThe above exception was the direct cause of the following exception:\n\nTraceback (most recent call last):\nRuntimeError: fallback also failed\n",
        "{\"input\": \"REDACTED_BY_LITELM\"\n\nThe above exception was the direct cause of the following exception:\n\nTraceback (most recent call last):\nRuntimeError: fallback also failed\n"
    )]
    #[case::string_before_the_router_truncation_note(
        "{\"input\": \"secret secret secret... [truncated 812 characters]",
        "{\"input\": \"REDACTED_BY_LITELM\"... [truncated 812 characters]"
    )]
    #[case::complete_string_quoting_the_truncation_note(
        "{\"input\": \"it says ... [truncated 5 characters] here\", \"model\": \"m\"}",
        "{\"input\": \"REDACTED_BY_LITELM\", \"model\": \"m\"}"
    )]
    #[case::cut_string_quoting_the_truncation_note_before_the_router_line(
        "{\"input\": \"pasted ... [truncated 120 characters] then secret tail\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted.",
        "{\"input\": \"REDACTED_BY_LITELM\"\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted."
    )]
    #[case::cut_string_quoting_the_truncation_note_runs_to_the_end(
        "{\"input\": \"pasted ... [truncated 120 characters] then secret tail",
        "{\"input\": \"REDACTED_BY_LITELM\""
    )]
    #[case::string_before_the_router_truncation_note_and_skipped_fallbacks(
        "{\"input\": \"secret secret... [truncated 812 characters] Fallback to a was skipped because the caller is not authorized to call it. Fallback to b, c was skipped because the caller is over budget for them. Fallback to d was skipped because the caller is over its per-model rate limit for it. Fallback to e, f was skipped because they cannot serve this call type.",
        "{\"input\": \"REDACTED_BY_LITELM\"... [truncated 812 characters] Fallback to a was skipped because the caller is not authorized to call it. Fallback to b, c was skipped because the caller is over budget for them. Fallback to d was skipped because the caller is over its per-model rate limit for it. Fallback to e, f was skipped because they cannot serve this call type."
    )]
    #[case::cut_string_quoting_the_truncation_note_and_a_skip_sentence_runs_to_the_end(
        "{\"input\": \"pasted ... [truncated 9 characters] Fallback to x was skipped because it cannot serve this call type. then secret tail",
        "{\"input\": \"REDACTED_BY_LITELM\""
    )]
    #[case::string_quoting_the_truncation_note_before_the_router_note_and_a_skipped_fallback(
        "{\"input\": \"pasted ... [truncated 9 characters] Fallback to secret-a secret secret... [truncated 812 characters] Fallback to s-4.1 was skipped because the caller is not authorized to call it.",
        "{\"input\": \"REDACTED_BY_LITELM\"... [truncated 812 characters] Fallback to s-4.1 was skipped because the caller is not authorized to call it."
    )]
    #[case::cut_string_with_words_between_quoted_skip_sentences_runs_to_the_end(
        "{\"input\": \"x ... [truncated 9 characters] Fallback to y was skipped because it cannot serve this call type. secret tail Fallback to z was skipped because it cannot serve this call type.",
        "{\"input\": \"REDACTED_BY_LITELM\""
    )]
    fn ends_a_cut_off_value_where_litellm_adds_text(#[case] text: &str, #[case] redacted: &str) {
        assert_eq!(redact_prompt_leaks_in_error_string(text), redacted);
    }

    #[rstest]
    #[case::closed_string_holding_the_router_line(
        "{\"input\": \"secret one\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted. secret two\", \"model\": \"m\"}",
        "{\"input\": \"REDACTED_BY_LITELM\", \"model\": \"m\"}"
    )]
    #[case::closed_string_holding_a_chained_traceback_line(
        "{\"input\": \"secret one\n\nThe above exception was the direct cause of the following exception:\n\nsecret two\"}",
        "{\"input\": \"REDACTED_BY_LITELM\"}"
    )]
    #[case::closed_string_holding_the_router_line_before_the_router_line(
        "{\"detail\": [{\"input\": \"secret one\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted. secret two\"}]}\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted.",
        "{\"detail\": [{\"input\": \"REDACTED_BY_LITELM\"}]}\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted."
    )]
    #[case::closed_escaped_string_holding_the_router_line(
        "{\"error\": \"{\\\"input\\\": \\\"secret one\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted. secret two\\\"}\"}",
        "{\"error\": \"{\\\"input\\\": \\\"REDACTED_BY_LITELM\\\"}\"}"
    )]
    #[case::closed_array_holding_the_router_line(
        "{\"messages\": [{\"role\": \"user\", \"content\": \"secret one\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted. secret two\"}], \"model\": \"m\"}",
        "{\"messages\": \"REDACTED_BY_LITELM\", \"model\": \"m\"}"
    )]
    #[case::closed_array_holding_the_router_line_before_the_router_line(
        "{\"messages\": [{\"content\": \"secret one\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted. secret two\"}]}\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted.",
        "{\"messages\": \"REDACTED_BY_LITELM\"}\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted."
    )]
    #[case::cut_string_holding_the_router_line_before_the_router_line(
        "{\"input\": \"secret one\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted. secret two\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted.",
        "{\"input\": \"REDACTED_BY_LITELM\"\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted."
    )]
    #[case::cut_array_holding_the_router_line_before_the_router_line(
        "{\"messages\": [{\"content\": \"secret one\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted. secret two\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted.",
        "{\"messages\": \"REDACTED_BY_LITELM\"\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted."
    )]
    #[case::cut_string_holding_both_lines_before_the_router_line(
        "{\"input\": \"secret one\n\nThe above exception was the direct cause of the following exception:\n\nsecret two\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted. secret three\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted.",
        "{\"input\": \"REDACTED_BY_LITELM\"\n\nLiteLLM: model group 'm' failed with the error above. No fallback was attempted."
    )]
    fn redacts_past_an_added_line_the_prompt_holds_itself(
        #[case] text: &str,
        #[case] redacted: &str,
    ) {
        assert_eq!(redact_prompt_leaks_in_error_string(text), redacted);
    }

    // Each file holds the calls `scripts/record_goldens.py` recorded from the Python helper
    #[rstest]
    #[case::prompt_leaks(
        include_str!("../tests/goldens/helpers/redact_prompt_leaks_in_error_string.jsonl"),
        |record: &Value| redact_prompt_leaks_in_error_string(text(argument(record, 0)))
    )]
    #[case::masked_ip_text(
        include_str!("../tests/goldens/helpers/masked_ip_text.jsonl"),
        |record: &Value| masked_ip_text(text(argument(record, 0)))
    )]
    #[case::raw_model_scrubbing(
        include_str!("../tests/goldens/helpers/scrub_raw_model_from_error_text.jsonl"),
        |record: &Value| scrub_raw_model_from_error_text(
            text(argument(record, 0)),
            &spellings(argument(record, 1)),
        )
    )]
    fn matches_every_recorded_python_call(
        #[case] goldens: &str,
        #[case] port: fn(&Value) -> String,
    ) {
        for record in helper_records(goldens) {
            assert_eq!(
                port(&record),
                text(field(&record, "output")),
                "{}",
                case(&record)
            );
        }
    }
}
