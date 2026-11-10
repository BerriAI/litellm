//! Tool name coding: `{prefix}{sep}{original}` and its inverse over the registered prefixes
//! (design §8.10.6).

use std::fmt;

const MAX_PREFIX_LEN: usize = 64;

/// The character between a server prefix and the upstream tool name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixSep(char);

impl PrefixSep {
    pub const DEFAULT: PrefixSep = PrefixSep('-');

    /// ASCII punctuation or symbol only, so a separator is never a letter or digit of a name.
    pub fn new(c: char) -> Option<PrefixSep> {
        (c.is_ascii_punctuation()).then_some(PrefixSep(c))
    }

    pub fn as_char(&self) -> char {
        self.0
    }
}

/// A server prefix: `[a-z0-9_]{1,64}`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Prefix(String);

impl Prefix {
    pub fn valid(s: &str) -> bool {
        !s.is_empty()
            && s.len() <= MAX_PREFIX_LEN
            && s.bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
    }

    pub fn new(s: &str) -> Option<Prefix> {
        Prefix::valid(s).then(|| Prefix(s.to_owned()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// An encoded, client-visible tool name.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ToolName(String);

impl ToolName {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ToolName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

pub fn encode(prefix: &Prefix, sep: PrefixSep, original: &str) -> ToolName {
    ToolName(format!("{}{}{original}", prefix.0, sep.0))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decoded<'a> {
    pub prefix: &'a Prefix,
    pub original: String,
}

/// Longest registered prefix `p` such that `external` starts with `p` followed by `sep`. The
/// original name may itself contain `sep`.
pub fn decode<'a>(registered: &'a [Prefix], sep: PrefixSep, external: &str) -> Option<Decoded<'a>> {
    registered
        .iter()
        .filter_map(|prefix| {
            external
                .strip_prefix(prefix.0.as_str())
                .and_then(|rest| rest.strip_prefix(sep.0))
                .map(|original| (prefix, original))
        })
        .max_by_key(|(prefix, _)| prefix.0.len())
        .map(|(prefix, original)| Decoded {
            prefix,
            original: original.to_owned(),
        })
}

/// A bare name resolves only when the scope holds exactly one server.
pub fn resolve_bare<'a>(scope_servers: &'a [Prefix], external: &str) -> Option<Decoded<'a>> {
    match scope_servers {
        [only] => Some(Decoded {
            prefix: only,
            original: external.to_owned(),
        }),
        _ => None,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Conflict {
    Duplicate(Prefix),
    Ambiguous { shorter: Prefix, longer: Prefix },
}

/// Prefixes that cannot be told apart when decoding: equal ones, and one that, followed by
/// `sep`, starts another (the longer prefix would shadow names of the shorter one).
pub fn detect_conflicts(prefixes: &[Prefix], sep: PrefixSep) -> Vec<Conflict> {
    let mut found = Vec::new();
    for (i, a) in prefixes.iter().enumerate() {
        for b in prefixes.iter().skip(i + 1) {
            if a == b {
                found.push(Conflict::Duplicate(a.clone()));
                continue;
            }
            let (shorter, longer) = if a.0.len() <= b.0.len() {
                (a, b)
            } else {
                (b, a)
            };
            let shadows = longer
                .0
                .strip_prefix(shorter.0.as_str())
                .is_some_and(|rest| rest.starts_with(sep.0));
            if shadows {
                found.push(Conflict::Ambiguous {
                    shorter: shorter.clone(),
                    longer: longer.clone(),
                });
            }
        }
    }
    found
}
