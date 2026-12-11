//! A url's `options`, the command line a Postgres backend reads at startup. The text is read as the server
//! reads it (`pg_split_opts` and `ParseLongOption` in Postgres), and only its settings can be sent, in the
//! three spellings Postgres takes: `-c name=value`, `-cname=value` and `--name=value`.

use std::iter;

/// The settings an `options` text sets, and the words in it that are not settings.
pub(crate) struct Options {
    pub settings: Vec<(String, String)>,
    pub unsent: Vec<String>,
}

impl Options {
    pub(crate) fn read(text: &str) -> Self {
        let words = read_words(&split(text));
        Self {
            settings: words
                .iter()
                .filter_map(|word| word.as_ref().ok())
                .cloned()
                .collect(),
            unsent: words
                .iter()
                .filter_map(|word| word.as_ref().err())
                .cloned()
                .collect(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Unit {
    Literal(char),
    Escape,
    Space,
}

/// Whitespace separates words, a backslash keeps the next character, and quotes are ordinary characters.
fn split(text: &str) -> Vec<String> {
    let units: Vec<Unit> = text
        .chars()
        .scan(false, |escaped, c| {
            let unit = match c {
                _ if *escaped => Unit::Literal(c),
                '\\' => Unit::Escape,
                ' ' | '\t' | '\n' | '\x0B' | '\x0C' | '\r' => Unit::Space,
                _ => Unit::Literal(c),
            };
            *escaped = unit == Unit::Escape;
            Some(unit)
        })
        .collect();
    units
        .split(|unit| *unit == Unit::Space)
        .filter(|word| !word.is_empty())
        .map(|word| {
            word.iter()
                .filter_map(|unit| match unit {
                    Unit::Literal(c) => Some(*c),
                    Unit::Escape | Unit::Space => None,
                })
                .collect()
        })
        .collect()
}

fn read_words(words: &[String]) -> Vec<Result<(String, String), String>> {
    let (read, rest) = match words {
        [] => return Vec::new(),
        [flag, value, rest @ ..] if flag == "-c" => (
            setting(value).ok_or_else(|| format!("{flag} {value}")),
            rest,
        ),
        [word, rest @ ..] => {
            let spelled = word.strip_prefix("-c").or_else(|| word.strip_prefix("--"));
            (spelled.and_then(setting).ok_or_else(|| word.clone()), rest)
        }
    };
    iter::once(read).chain(read_words(rest)).collect()
}

fn setting(text: &str) -> Option<(String, String)> {
    let (name, value) = text.split_once('=')?;
    Some((name.replace('-', "_"), value.to_owned()))
}
