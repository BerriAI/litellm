use std::{borrow::Cow, fmt, ops::Range};

use aho_corasick::AhoCorasick;
use fancy_regex::Regex;

pub const REDACTED: &str = "REDACTED";

#[cfg(test)]
const DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH: usize = 16;

/// How a secret pattern is searched for.
#[derive(Clone, Copy)]
enum Shape {
    /// No lookaround, so it runs on the regex crate's automata in one set with every other plain pattern.
    Plain,
    /// Written with lookaround, and searched on the regex crate's automata as `pattern`: the same matches with each
    /// lookaround matched as `before` bytes ahead of the match or `after` bytes behind it, which are then left out.
    /// With a gate it is only searched in text holding one of the gate's literals.
    Rewritten {
        pattern: &'static str,
        before: usize,
        after: usize,
        gate: Option<Gate>,
    },
    /// Written with lookaround the automata cannot run, so it runs on `fancy_regex`'s backtracking matcher, and only
    /// in text holding one of the gate's literals.
    Around(Gate),
}

/// Literals of which every match of a pattern holds one, whatever the letters' case.
type Gate = &'static [&'static str];

/// A pattern written after `(?<=[?&])`, which matches the `?` or `&` instead.
const fn after_query(pattern: &'static str) -> Shape {
    Shape::Rewritten {
        pattern,
        before: 1,
        after: 0,
        gate: None,
    }
}

/// A line break in a quoted string to sign: a newline, or one escaped once or twice.
macro_rules! sigv4_line_break {
    () => {
        r"(?:\n|\\{1,2}n)"
    };
}

/// The string to sign a SigV4 error quotes, from its algorithm and timestamp lines to the quote AWS closes it with
/// right after its credential scope and request hash lines, or to the end of a text cut short before that quote.
const QUOTED_STRING_TO_SIGN: &str = concat!(
    r"'AWS4-HMAC-SHA256",
    sigv4_line_break!(),
    r"[0-9]{8}T[0-9]{6}Z",
    sigv4_line_break!(),
    r"(?:[0-9]{8}/[a-z0-9-]+/[a-z0-9-]+/aws4_request",
    sigv4_line_break!(),
    r"[0-9a-f]{64}\\{0,2}'|[\s\S]*\z)",
);

/// A header name in a canonical request: an HTTP token, which the canonical request writes in lowercase.
const SIGV4_HEADER_NAME: &str = r"[a-z0-9!#$%&'*+.^_`|~-]+";

/// The canonical request a SigV4 error quotes, with its line breaks escaped as `line_break` and a header value made of
/// any `header_value_character`, which never reads as that line break. It runs from its opening quote to the quote AWS
/// closes it with right after its signed headers and payload hash lines, so a quote in a header value never ends it,
/// or, cut short before that quote, to the end of the text once it reaches an `x-amz-` header line, which every SigV4
/// request signs ahead of the session token. Quoted text that only opens like a canonical request is kept.
fn quoted_canonical_request(
    line_break: &str,
    header_value_character: &str,
) -> (Cow<'static, str>, Shape) {
    let header_line = format!("{SIGV4_HEADER_NAME}:{header_value_character}*");
    (
        Cow::Owned(format!(
            concat!(
                r"'(?:GET|HEAD|POST|PUT|PATCH|DELETE){lb}/[^\s'\\]*{lb}[^\s'\\]*{lb}",
                r"(?:{hl}(?:{lb}{hl})*{lb}{lb}{name}(?:;{name})*{lb}",
                r"(?:[0-9a-f]{{64}}|UNSIGNED-PAYLOAD|STREAMING-[A-Z0-9-]+)\\{{0,2}}'",
                r"|(?:{hl}{lb})*?x-amz-[\s\S]*\z)",
            ),
            lb = line_break,
            hl = header_line,
            name = SIGV4_HEADER_NAME,
        )),
        Shape::Plain,
    )
}

/// The secret patterns in the order they take precedence: where two match at the same place the first one wins.
fn secret_patterns(minimum_custom_key_length: usize) -> Vec<(Cow<'static, str>, Shape)> {
    let sk_suffix_length = minimum_custom_key_length.saturating_sub("sk-".len());
    let plain = |pattern: &'static str| (Cow::Borrowed(pattern), Shape::Plain);
    vec![
        plain(r"-----BEGIN[A-Z \-]*PRIVATE KEY-----[\s\S]*?-----END[A-Z \-]*PRIVATE KEY-----"),
        plain(r"\bya29\.[A-Za-z0-9_.~+/-]+"),
        plain(r#"(?:client_secret|azure_password|azure_username)\s+[^\s,'"})\]{}>]+"#),
        plain(r"(?:AKIA|ASIA)[0-9A-Z]{16}"),
        (
            Cow::Borrowed(concat!(
                r#"(?:(?<=x-amz-security-token[:=])|(?<=x-amz-security-token: )|"#,
                r#"(?<=x-amz-security-token['"][:=]['"])|(?<=x-amz-security-token['"][:=] ['"]))"#,
                r#"[A-Za-z0-9+/=%]+"#,
            )),
            Shape::Around(&["x-amz-security-token"]),
        ),
    ]
    .into_iter()
    .chain([
        quoted_canonical_request(r"\n", r"[^\n]"),
        quoted_canonical_request(r"\\n", r"(?:[^\\\n]|\\[^n\n])"),
        quoted_canonical_request(
            r"\\\\n",
            r"(?:[^\\\n]|\\[^\\\n]|\\\\(?:[^\\\nn]|\\[^\\\n]|\\\\))",
        ),
        plain(QUOTED_STRING_TO_SIGN),
        plain(r"<Token-\d+>[^<]*</Token-\d+>"),
        plain(r"<CanonicalRequest(?:Bytes)?>[^<]*</CanonicalRequest(?:Bytes)?>"),
        plain(r"<StringToSign(?:Bytes)?>[^<]*</StringToSign(?:Bytes)?>"),
        plain(r"<SignatureProvided>[^<]*</SignatureProvided>"),
        plain(r"Bearer\s+[A-Za-z0-9\-._~+/]{10,}=*"),
        plain(r"Basic\s+[A-Za-z0-9+/]{10,}={0,2}"),
        (
            Cow::Owned(format!(r"sk-[A-Za-z0-9\-_]{{{sk_suffix_length},}}")),
            Shape::Plain,
        ),
        (
            Cow::Borrowed(
                r#"(?<=[?&])(?:api[_-]?key|\w*(?:token|password|passwd|client_secret|secret_key|_secret))=[^\s&'"]+"#,
            ),
            after_query(
                r#"[?&](?:api[_-]?key|\w*(?:token|password|passwd|client_secret|secret_key|_secret))=[^\s&'"]+"#,
            ),
        ),
        plain(r#"(?:api[_-]?key)['"]?\s*[:=]\s*['"]?[^\s,'"})\]{}>]{8,}"#),
        plain(r#"(?:x-api-key|api-key)['"]?\s*[:=]\s*['"]?[^\s,'"})\]{}>]+"#),
        plain(r"x-ak-[A-Za-z0-9\-_]{20,}"),
        plain(r"AIza[0-9A-Za-z\-_]{35}"),
        (
            Cow::Borrowed(r#"(?<=[?&])key=[^\s&'"]{8,}"#),
            after_query(r#"[?&]key=[^\s&'"]{8,}"#),
        ),
        (
            Cow::Borrowed(
                r#"(?:^|(?<=\W))\w*(?:password|passwd|client_secret|secret_key|_secret)['"]?\s*[:=]\s*['"]?[^\s,'"})\]{}>]+"#,
            ),
            // Every match starts with a word character, so "at the start or after a non-word character" is a word
            // boundary.
            Shape::Rewritten {
                pattern: r#"\b\w*(?:password|passwd|client_secret|secret_key|_secret)['"]?\s*[:=]\s*['"]?[^\s,'"})\]{}>]+"#,
                before: 0,
                after: 0,
                gate: Some(&["passw", "client_secret", "secret_key", "_secret"]),
            },
        ),
        (
            Cow::Borrowed(r#"(?<=://)[^\s'":]{0,4096}:[^\s'"]{1,4096}(?=@)"#),
            // Its bounded repeats make an automaton past the regex crate's size limit.
            Shape::Around(&["://"]),
        ),
        plain(r"dapi[0-9a-f]{32}"),
        plain(r#"litellm\.[A-Za-z0-9_]*_key['"]?\s*[:=]\s*['"]?[^\s,'"})\]{}>]+"#),
        plain(
            r#"private_key['"]?\s*[:=]\s*['"]?(?:-----BEGIN[A-Z \-]*PRIVATE KEY-----[\s\S]*?-----END[A-Z \-]*PRIVATE KEY-----|[^\s,'"})\]{}>]+)"#,
        ),
        plain(concat!(
            r"(?:master_key|xai_key|database_url|db_url|connection_string|",
            r"aws_secret_access_key|aws_session_token|aws_access_key_id|s3_secret_access_key|s3_access_key_id|",
            r"signing_key|encryption_key|",
            r"auth_token|access_token|refresh_token|authorization_token|",
            r"slack_webhook_url|webhook_url|",
            r"database_connection_string|",
            r"huggingface_token|jwt_secret)",
            r#"['"]?\s*[:=]\s*['"]?(?:(?:Bearer|Basic)\s+)?[^\s,'"})\]{}>]+"#,
        )),
        (
            Cow::Borrowed(concat!(
                r#"\bauthorization['"]\s*[:=]\s*['"]?"#,
                r#"(?!(?:null|None|true|false)(?![^\s,'"})\]{}>])|(?:(?:Bearer|Basic)\s+)?[^\s,'"})\]{}>]*\*{3})"#,
                r#"(?:(?:Bearer|Basic)\s+)?[^\s,'"})\]{}>]+"#,
            )),
            Shape::Around(&["authorization"]),
        ),
        plain(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*"),
        (
            Cow::Borrowed(r"(?<=[?&])sig=[A-Za-z0-9%+/=]+"),
            after_query(r"[?&]sig=[A-Za-z0-9%+/=]+"),
        ),
        plain(r#"\{[^{}]*"type"\s*:\s*"service_account"[^{}]*(?:\{[^{}]*\}[^{}]*)*\}"#),
    ])
    .collect()
}

/// Letters outside ASCII that match an ASCII letter of a gate's literal when case is ignored: KELVIN SIGN for `k`
/// and LATIN SMALL LETTER LONG S for `s`. Text holding one opens every gate, since the literal search reads ASCII.
const FOLDS_TO_ASCII: [char; 2] = ['\u{212A}', '\u{017F}'];

/// The secret patterns, searched in units on two engines with the match order of one alternation of them all.
#[derive(Clone, Debug)]
struct Patterns {
    units: Vec<Engine>,
    /// The units every text is searched with, as a bit per unit.
    ungated: u64,
    /// Every gate's literals, ASCII case ignored. A literal's pattern id indexes `opens`.
    gates: AhoCorasick,
    /// The units a gate literal opens.
    opens: Vec<u64>,
}

#[derive(Clone, Debug)]
enum Engine {
    /// Patterns searched at once, each matching `before` bytes ahead of what it finds and `after` bytes behind it. A
    /// match's pattern id indexes `precedence`.
    Automata {
        regex: regex_automata::meta::Regex,
        precedence: Vec<usize>,
        before: usize,
        after: usize,
    },
    Backtracking {
        regex: Regex,
        precedence: usize,
    },
}

/// The next match of a unit at or after some offset: its range and the precedence of its pattern, or that there is
/// none.
type Next = Option<(Range<usize>, usize)>;

impl Engine {
    fn next(&self, text: &str, from: usize) -> fancy_regex::Result<Next> {
        Ok(match self {
            Self::Automata {
                regex,
                precedence,
                before,
                after,
            } => regex
                .search(&regex_automata::Input::new(text).range(from.saturating_sub(*before)..))
                .map(|found| {
                    (
                        found.start() + before..found.end() - after,
                        precedence[found.pattern().as_usize()],
                    )
                }),
            Self::Backtracking { regex, precedence } => regex
                .find_from_pos(text, from)?
                .map(|found| (found.range(), *precedence)),
        })
    }
}

/// Patterns that share an automaton: their trim and gate, and each one with its precedence.
struct Group {
    trim: (usize, usize),
    gate: Option<Gate>,
    patterns: Vec<(Cow<'static, str>, usize)>,
}

impl Patterns {
    fn new(patterns: Vec<(Cow<'static, str>, Shape)>) -> Self {
        let mut groups: Vec<Group> = Vec::new();
        let mut around = Vec::new();
        for (precedence, (pattern, shape)) in patterns.into_iter().enumerate() {
            let (searched, trim, gate) = match shape {
                Shape::Plain => (pattern, (0, 0), None),
                Shape::Rewritten {
                    pattern,
                    before,
                    after,
                    gate,
                } => (Cow::Borrowed(pattern), (before, after), gate),
                Shape::Around(gate) => {
                    around.push((pattern, precedence, gate));
                    continue;
                }
            };
            // A Unicode word boundary keeps a set of patterns off the DFA, so a pattern holding one is searched
            // alone, where a literal in it is found first. A gated pattern is searched alone so that its gate closes
            // only it.
            let shares = gate.is_none() && !searched.contains(r"\b");
            match groups
                .iter_mut()
                .find(|group| shares && group.gate.is_none() && group.trim == trim)
            {
                Some(group) => group.patterns.push((searched, precedence)),
                None => groups.push(Group {
                    trim,
                    gate,
                    patterns: vec![(searched, precedence)],
                }),
            }
        }

        let mut units = Vec::new();
        let mut gated = Vec::new();
        for group in groups {
            if let Some(gate) = group.gate {
                gated.push((units.len(), gate));
            }
            let (searched, precedence): (Vec<_>, Vec<_>) = group.patterns.into_iter().unzip();
            units.push(Engine::Automata {
                regex: regex_automata::meta::Regex::builder()
                    .syntax(regex_automata::util::syntax::Config::new().case_insensitive(true))
                    .build_many(&searched)
                    .expect("secret redaction patterns compile"),
                precedence,
                before: group.trim.0,
                after: group.trim.1,
            });
        }
        for (pattern, precedence, gate) in around {
            gated.push((units.len(), gate));
            units.push(Engine::Backtracking {
                regex: Regex::new(&format!("(?i){pattern}"))
                    .expect("secret redaction patterns compile"),
                precedence,
            });
        }
        assert!(units.len() <= 64, "a gate opens at most 64 units");

        let mut literals: Vec<&str> = Vec::new();
        let mut opens = Vec::new();
        let mut ungated = u64::MAX >> (64 - units.len());
        for (unit, gate) in gated {
            ungated &= !(1 << unit);
            for literal in gate {
                match literals.iter().position(|known| known == literal) {
                    Some(known) => opens[known] |= 1 << unit,
                    None => {
                        literals.push(literal);
                        opens.push(1 << unit);
                    }
                }
            }
        }
        Self {
            units,
            ungated,
            gates: AhoCorasick::builder()
                .ascii_case_insensitive(true)
                .build(&literals)
                .expect("gate literals build"),
            opens,
        }
    }

    /// The units that can match somewhere in `text`.
    fn candidate_units(&self, text: &str) -> u64 {
        if !text.is_ascii() && text.contains(FOLDS_TO_ASCII) {
            return u64::MAX;
        }
        let all = u64::MAX >> (64 - self.units.len());
        let mut open = self.ungated;
        for found in self.gates.find_overlapping_iter(text) {
            open |= self.opens[found.pattern().as_usize()];
            if open == all {
                break;
            }
        }
        open
    }

    fn is_match(&self, text: &str) -> fancy_regex::Result<bool> {
        let open = self.candidate_units(text);
        for (index, unit) in self.units.iter().enumerate() {
            if open & (1 << index) != 0 && unit.next(text, 0)?.is_some() {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Every match in `text`, in order and apart, as one alternation of the patterns would find them: the leftmost
    /// match, and of those starting there the one whose pattern comes first.
    fn cuts(&self, text: &str) -> fancy_regex::Result<Vec<Range<usize>>> {
        let open = self.candidate_units(text);
        let mut next: Vec<Option<Next>> = (0..self.units.len())
            .map(|unit| (open & (1 << unit) == 0).then_some(None))
            .collect();
        let mut cuts = Vec::new();
        let mut from = 0;
        while from <= text.len() {
            for (unit, next) in self.units.iter().zip(&mut next) {
                if stale(next, from) {
                    *next = Some(unit.next(text, from)?);
                }
            }
            let first = next
                .iter()
                .filter_map(|next| next.clone().flatten())
                .min_by_key(|(range, precedence)| (range.start, *precedence));
            let Some((range, _)) = first else {
                break;
            };
            from = if range.is_empty() {
                range.end + text[range.end..].chars().next().map_or(1, char::len_utf8)
            } else {
                range.end
            };
            cuts.push(range);
        }
        Ok(cuts)
    }
}

/// Whether a unit's next match has to be searched for again from `from`. A match found from an earlier offset that
/// starts at or after `from` is still the next one, and a unit with no match left has none later either.
fn stale(next: &Option<Next>, from: usize) -> bool {
    match next {
        None => true,
        Some(None) => false,
        Some(Some((range, _))) => range.start < from,
    }
}

/// Text as it reads with its secrets redacted: the text itself and the ranges of it that are written as `REDACTED`.
/// The redacted string is only built when something asks for it.
#[derive(Clone, PartialEq, Eq)]
pub struct Redacted<'a> {
    text: &'a str,
    cuts: Vec<Range<usize>>,
}

impl<'a> Redacted<'a> {
    /// `text` with `cuts` written as `REDACTED`. The cuts must be in order and apart, inside the text and on its
    /// character boundaries, which debug builds check.
    fn new(text: &'a str, cuts: Vec<Range<usize>>) -> Self {
        debug_assert!(
            cuts.iter().all(|cut| cut.start <= cut.end
                && cut.end <= text.len()
                && text.is_char_boundary(cut.start)
                && text.is_char_boundary(cut.end)),
            "a cut lies outside the text or splits a character: {cuts:?}"
        );
        debug_assert!(
            cuts.windows(2).all(|pair| pair[0].end <= pair[1].start),
            "cuts are out of order or overlap: {cuts:?}"
        );
        Self { text, cuts }
    }

    /// The text with nothing in it redacted.
    pub fn clean(text: &'a str) -> Self {
        Self {
            text,
            cuts: Vec::new(),
        }
    }

    /// The text redacted whole, written as one `REDACTED`.
    fn whole(text: &'a str) -> Self {
        Self {
            text,
            cuts: std::iter::once(0..text.len()).collect(),
        }
    }

    /// Whether nothing in the text was redacted.
    pub fn is_clean(&self) -> bool {
        self.cuts.is_empty()
    }

    /// The text as it was given.
    pub fn original(&self) -> &'a str {
        self.text
    }

    /// The ranges of the original text that are written as `REDACTED`, in order and apart.
    pub fn cuts(&self) -> &[Range<usize>] {
        &self.cuts
    }

    /// The redacted text, borrowed when nothing in it was redacted.
    pub fn into_cow(self) -> Cow<'a, str> {
        if self.is_clean() {
            return Cow::Borrowed(self.text);
        }
        Cow::Owned(self.to_string())
    }
}

/// Written as the redacted text, so that debugging output never shows what was hidden.
impl fmt::Debug for Redacted<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.to_string(), formatter)
    }
}

impl fmt::Display for Redacted<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut from = 0;
        for cut in &self.cuts {
            formatter.write_str(&self.text[from..cut.start])?;
            formatter.write_str(REDACTED)?;
            from = cut.end;
        }
        formatter.write_str(&self.text[from..])
    }
}

#[derive(Clone, Debug)]
pub struct SecretRedactor {
    patterns: Patterns,
    internal_pattern: regex::Regex,
}

impl SecretRedactor {
    pub fn new(minimum_custom_key_length: usize) -> Self {
        let patterns = Patterns::new(secret_patterns(minimum_custom_key_length));
        // A hostname is matched only from the start of its run of letters, digits, hyphens and dots, as the Python
        // pattern's lookbehind does, with what comes before the run matched as `before` and written back, since the
        // regex crate has no lookbehind. Its automata keep a long run linear, where fancy-regex backtracks on `\b`.
        let internal_pattern = regex::Regex::new(concat!(
            r#"(?i)/(?:etc|var|opt|usr|home|root|private|Users|tmp|mnt|srv)/[^\s'"\)\]}>,]+|"#,
            r#"[A-Za-z]:\\[^\s'"\)\]}>,]+|"#,
            r"(?P<before>^|[^A-Za-z0-9.-]|(?:^|[^A-Za-z0-9-])\.)",
            r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:internal|local|corp|lan|intra|private)\b|",
            r"\b(?:10(?:\.\d{1,3}){3}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}|",
            r"192\.168(?:\.\d{1,3}){2}|127(?:\.\d{1,3}){3})\b",
        ))
        .expect("internal detail patterns compile");
        Self {
            patterns,
            internal_pattern,
        }
    }

    pub fn redact(&self, value: &str) -> String {
        self.try_redact(value)
            .map(Cow::into_owned)
            .unwrap_or_else(|_| REDACTED.to_owned())
    }

    /// `value` with its secrets written as `REDACTED`, borrowed when it holds none.
    pub fn try_redact<'a>(&self, value: &'a str) -> fancy_regex::Result<Cow<'a, str>> {
        self.find(value).map(Redacted::into_cow)
    }

    /// Where `value` holds secrets, as a view over it that writes `REDACTED` over each one. Nothing is copied, and
    /// a value with no secret in it is written as it is.
    pub fn find<'a>(&self, value: &'a str) -> fancy_regex::Result<Redacted<'a>> {
        Ok(Redacted::new(value, self.patterns.cuts(value)?))
    }

    pub fn try_redact_structured(
        &self,
        key: Option<&str>,
        value: &str,
    ) -> fancy_regex::Result<String> {
        self.find_structured(key, value)
            .map(|found| found.into_cow().into_owned())
    }

    /// Where `value` holds secrets when it is logged under `key`: the secrets in it, or, when it holds none but
    /// reads as one beside its key, such as any value under `api_key`, all of it.
    pub fn find_structured<'a>(
        &self,
        key: Option<&str>,
        value: &'a str,
    ) -> fancy_regex::Result<Redacted<'a>> {
        let found = self.find(value)?;
        let Some(key) = key.filter(|_| found.is_clean()) else {
            return Ok(found);
        };
        Ok(if self.patterns.is_match(&format!("'{key}': '{value}'"))? {
            Redacted::whole(value)
        } else {
            found
        })
    }

    pub fn try_redact_internal(&self, value: &str) -> fancy_regex::Result<String> {
        let without_traceback = value
            .split_once("Traceback (most recent call last):")
            .map_or(value, |(prefix, _)| prefix.trim_end());
        Ok(self
            .internal_pattern
            .replace_all(
                &self.try_redact(without_traceback)?,
                |found: &regex::Captures<'_>| {
                    let before = found.name("before").map_or("", |before| before.as_str());
                    format!("{before}{REDACTED}")
                },
            )
            .into_owned())
    }
}

#[cfg(test)]
mod tests {
    use fancy_regex::NoExpand;

    use super::*;

    #[rstest::rstest]
    #[case::bearer("auth failed: Bearer abcdefghijklmnop", "auth failed: REDACTED")]
    #[case::sk_key("key sk-abcdefghijklmnopqrstuvwxyz rejected", "key REDACTED rejected")]
    #[case::short_sk_key_is_kept("sk-abc", "sk-abc")]
    #[case::query_param("GET /v1?api_key=secret123&x=1", "GET /v1?REDACTED&x=1")]
    #[case::dict_repr("{'api_key': 'abcdefghij'}", "{'REDACTED'}")]
    #[case::url_credentials("postgres://user:pass@host/db", "postgres://REDACTED@host/db")]
    #[case::case_insensitive("BEARER ABCDEFGHIJKLMNOP", "REDACTED")]
    #[case::aws_key("AKIAABCDEFGHIJKLMNOP", "REDACTED")]
    #[case::aws_key_in_a_credential_scope(
        concat!("Credential=AKIA", "IOSFODNN7EXAMPLE/20261222/us-west-2/bedrock/aws4_request, SignedHeaders=host"),
        "Credential=REDACTED/20261222/us-west-2/bedrock/aws4_request, SignedHeaders=host"
    )]
    #[case::aws_key_in_s3_xml(
        concat!("<AWSAccessKeyId>ASIA", "IOSFODNN7EXAMPLE</AWSAccessKeyId>"),
        "<AWSAccessKeyId>REDACTED</AWSAccessKeyId>"
    )]
    #[case::aws_key_in_escaped_quotes(
        concat!(r#"{\"AWSAccessKeyId\":\"AKIA"#, r#"IOSFODNN7EXAMPLE\"}"#),
        r#"{\"AWSAccessKeyId\":\"REDACTED\"}"#
    )]
    #[case::aws_key_between_escaped_newlines(
        concat!(r"Credential\nAKIA", r"IOSFODNN7EXAMPLE\n20261222"),
        r"Credential\nREDACTED\n20261222"
    )]
    #[case::aws_key_after_a_unicode_escape(
        concat!(r"\u003eAKIA", r"IOSFODNN7EXAMPLE\u003c"),
        r"\u003eREDACTED\u003c"
    )]
    #[case::aws_key_in_a_url_encoded_credential(
        concat!("X-Amz-Credential%3DAKIA", "IOSFODNN7EXAMPLE%2F20261222%2Fus-west-2%2Fs3%2Faws4_request"),
        "X-Amz-Credential%3DREDACTED%2F20261222%2Fus-west-2%2Fs3%2Faws4_request"
    )]
    #[case::aws_key_in_url_encoded_quotes(concat!("%22AKIA", "IOSFODNN7EXAMPLE%22"), "%22REDACTED%22")]
    #[case::aws_key_after_a_letter(concat!("xAKIA", "IOSFODNN7EXAMPLE"), "xREDACTED")]
    #[case::aws_key_after_a_digit(concat!("1AKIA", "IOSFODNN7EXAMPLE"), "1REDACTED")]
    #[case::sas_signature("https://x.blob/a?sv=1&sig=abc%2B=", "https://x.blob/a?sv=1&REDACTED")]
    #[case::aws_session_token_header(
        concat!(r"host:bedrock-runtime.us-west-2.amazonaws.com\nx-amz-security-token:Fwo", r"GZXIvYXdz/token+value==\n\nhost;x-amz-security-token"),
        r"host:bedrock-runtime.us-west-2.amazonaws.com\nx-amz-security-token:REDACTED\n\nhost;x-amz-security-token"
    )]
    #[case::aws_session_token_query(
        concat!("GET /k?X-Amz-Security-Token=Fwo", "GZXIvYXdz%2Ftoken&X-Amz-Date=1"),
        "GET /k?X-Amz-Security-Token=REDACTED&X-Amz-Date=1"
    )]
    #[case::s3_echoed_token(
        concat!("<Code>InvalidToken</Code><Token-0>Fwo", "GZXIvYXdz/token==</Token-0><RequestId>"),
        "<Code>InvalidToken</Code>REDACTED<RequestId>"
    )]
    #[case::s3_canonical_request_bytes(
        "<CanonicalRequestBytes>50 55 54 0a</CanonicalRequestBytes><RequestId>",
        "REDACTED<RequestId>"
    )]
    #[case::sigv4_quoted_canonical_string(
        r"should have been\n'POST\n/model/m/converse\n\nhost:h\n\nhost\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'\n\nThe String-to-Sign",
        r"should have been\nREDACTED\n\nThe String-to-Sign"
    )]
    #[case::s3_quoted_unsigned_canonical_request(
        "should have been\n'PUT\n/b/k\n\nhost:h\nx-amz-security-token:FwoG\n\nhost;x-amz-security-token\nUNSIGNED-PAYLOAD'\n.",
        "should have been\nREDACTED\n."
    )]
    #[case::canonical_request_cut_short(
        r"should have been\n'POST\n/model/m/converse\n\nhost:bedrock-runtime.us-west-2.amazonaws.com\nx-amz-date:2026",
        r"should have been\nREDACTED"
    )]
    #[case::canonical_request_cut_short_after_an_x_amz_line(
        "should have been\n'POST\n/model/m/converse\n\nhost:h\nx-amz-date:20261222T072030Z\nx-amz-security-token:Fwo",
        "should have been\nREDACTED"
    )]
    #[case::canonical_request_with_a_quote_in_a_header_value(
        "should have been\n'POST\n/m\n\nhost:h\nx-amz-meta-note:it's here\nx-amz-security-token:FwoG\n\nhost;x-amz-meta-note;x-amz-security-token\nUNSIGNED-PAYLOAD'\nafter",
        "should have been\nREDACTED\nafter"
    )]
    #[case::canonical_request_closed_by_a_twice_escaped_line_break(
        r"'GET\\n/m\\n\\nhost:h\\n\\nhost\\nUNSIGNED-PAYLOAD'\\n\\nkept'",
        r"REDACTED\\n\\nkept'"
    )]
    #[case::canonical_request_with_an_underscore_in_a_header_name(
        "should have been\n'POST\n/m\n\nhost:h\nmy_header:x\n\nhost;my_header\nUNSIGNED-PAYLOAD'\nafter",
        "should have been\nREDACTED\nafter"
    )]
    #[case::canonical_request_with_an_escaped_backslash_before_an_n_in_a_header_value(
        r"should have been\n'POST\n/m\n\na-path:C:\\new\nhost:h\n\na-path;host\nUNSIGNED-PAYLOAD'\nafter",
        r"should have been\nREDACTED\nafter"
    )]
    #[case::blocks_closed_without_a_line_break(
        concat!(
            "should have been\n'POST\n/m\n\nhost:h\n\nhost\n",
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'. Check the signing key.\n",
            "'AWS4-HMAC-SHA256\n20261222T072030Z\n20261222/us-west-2/bedrock/aws4_request\n",
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'\"}",
        ),
        "should have been\nREDACTED. Check the signing key.\nREDACTED\"}"
    )]
    #[case::canonical_request_cut_short_after_a_value_ending_in_a_quote(
        r"should have been\n'POST\n/m\n\nhost:h\nx-amz-meta-note:here'\nx-amz-security-token:Fwo",
        r"should have been\nREDACTED"
    )]
    #[case::string_to_sign_cut_short(
        "should have been\n'AWS4-HMAC-SHA256\n20261222T072030Z\n20261222/us-we",
        "should have been\nREDACTED"
    )]
    #[case::sigv4_quoted_string_to_sign(
        "should have been\n'AWS4-HMAC-SHA256\n20261222T072030Z\n20261222/us-west-2/bedrock/aws4_request\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'\n",
        "should have been\nREDACTED\n"
    )]
    #[case::canonical_string_in_a_bytes_repr(
        r#"b'{"message":"should have been\\n\'POST\\n/m\\n\\nhost:h\\n\\nhost\\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855\'\\n"}'"#,
        r#"b'{"message":"should have been\\n\REDACTED\\n"}'"#
    )]
    #[case::quoted_route_is_kept(
        "Invalid value for 'input': 'POST\n/v1/users is the route'.",
        "Invalid value for 'input': 'POST\n/v1/users is the route'."
    )]
    #[case::quoted_route_with_escaped_newlines_is_kept(
        r"Invalid value for 'input': 'GET\n/health\nhost;x-amz-date\nnot-a-payload-hash'.",
        r"Invalid value for 'input': 'GET\n/health\nhost;x-amz-date\nnot-a-payload-hash'."
    )]
    #[case::quoted_text_opening_like_a_canonical_request_is_kept(
        "Invalid value for 'input': 'GET\n/v1/users\n\nhost:example.com is wrong'. Please fix the request and retry.",
        "Invalid value for 'input': 'GET\n/v1/users\n\nhost:example.com is wrong'. Please fix the request and retry."
    )]
    #[case::escaped_text_opening_like_a_canonical_request_is_kept(
        r"Invalid value for 'input': 'GET\n/v1/users\n\nhost:example.com is wrong'. Please fix the request and retry.",
        r"Invalid value for 'input': 'GET\n/v1/users\n\nhost:example.com is wrong'. Please fix the request and retry."
    )]
    #[case::model_name_opening_like_a_canonical_request_is_kept(
        concat!(
            "/chat/completions: Invalid model name passed in model='GET\n/x\n\nhost:qa. ",
            "Call `/v1/models` to view available models for your key."
        ),
        concat!(
            "/chat/completions: Invalid model name passed in model='GET\n/x\n\nhost:qa. ",
            "Call `/v1/models` to view available models for your key."
        )
    )]
    #[case::quoted_scheme_name_is_kept(
        "Invalid value for 'scheme': 'AWS4-HMAC-SHA256\nis not accepted here'.",
        "Invalid value for 'scheme': 'AWS4-HMAC-SHA256\nis not accepted here'."
    )]
    #[case::s3_signature_elements(
        "<StringToSign>AWS4-HMAC-SHA256\n2026</StringToSign><SignatureProvided>9f2c</SignatureProvided><RequestId>",
        "REDACTEDREDACTED<RequestId>"
    )]
    #[case::password_needs_word_boundary("db_password=hunter2", "REDACTED")]
    #[case::plain_text_is_kept(r#"{"message": "rejected"}"#, r#"{"message": "rejected"}"#)]
    #[case::mcp_authorization_token(
        r#"{"name": "docs", "authorization_token": "opaque-mcp-credential"}"#,
        r#"{"name": "docs", "REDACTED"}"#
    )]
    #[case::auth_scheme_under_a_key_name(
        r#""authorization_token": "Bearer opaque-mcp-credential", "name": "docs""#,
        r#""REDACTED", "name": "docs""#
    )]
    #[case::mcp_tool_authorization(
        r#"{"server_label": "docs", "authorization": "opaque-mcp-credential"}"#,
        r#"{"server_label": "docs", "REDACTED"}"#
    )]
    #[case::masked_authorization_header_keeps_its_name(
        "-H 'Authorization: Bearer sk-p****abcd'",
        "-H 'Authorization: Bearer sk-p****abcd'"
    )]
    #[case::masked_authorization_value_is_kept(
        r#"{"Authorization": "Bearer sk-p****abcd"}"#,
        r#"{"Authorization": "Bearer sk-p****abcd"}"#
    )]
    #[case::authorization_inside_another_key_name_is_kept(
        r#"{"requires_authorization": true, "x_authorization": "on"}"#,
        r#"{"requires_authorization": true, "x_authorization": "on"}"#
    )]
    #[case::literal_authorization_value_is_kept(
        r#"{"authorization": null}"#,
        r#"{"authorization": null}"#
    )]
    #[case::authorization_that_only_starts_with_a_literal(
        r#"{"authorization": "null-opaque-mcp-credential"}"#,
        r#"{"REDACTED"}"#
    )]
    #[case::bearer_mcp_tool_authorization(
        r#"{"authorization": "Bearer opaque-mcp-credential"}"#,
        r#"{"REDACTED"}"#
    )]
    fn redacts_the_same_spans_as_the_python_patterns(#[case] input: &str, #[case] expected: &str) {
        assert_eq!(
            SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH).redact(input),
            expected
        );
    }

    #[rstest::rstest]
    #[case::last_value_ends_in_a_quote(
        "x-amz-date:20261222T072030Z\nx-amz-meta-note:here'\n",
        "host;x-amz-date;x-amz-meta-note"
    )]
    #[case::quote_inside_a_value(
        "x-amz-meta-note:it's here\nx-amz-security-token:FwoG\n",
        "host;x-amz-meta-note;x-amz-security-token"
    )]
    #[case::value_before_the_token_ends_in_a_quote(
        "x-amz-meta-note:here'\nx-amz-security-token:FwoG\n",
        "host;x-amz-meta-note;x-amz-security-token"
    )]
    fn a_quote_in_a_signed_header_value_never_closes_the_canonical_request(
        #[case] headers: &str,
        #[case] signed_headers: &str,
        #[values("\n", r"\n", r"\\n")] line_break: &str,
    ) {
        let echoed = format!(
            concat!(
                "should have been\n'POST\n/model/m/converse\n\nhost:bedrock-runtime.us-west-2.amazonaws.com\n",
                "{headers}\n{signed_headers}\n",
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'\n\n",
                "The String-to-Sign should have been\n'AWS4-HMAC-SHA256\n20261222T072030Z\n",
                "20261222/us-west-2/bedrock/aws4_request\n",
                "7a69286f0a2c6c1a92b5b4ae4b1b5e6e8d3bd1b2f45c5f0e7c1e3e1d3f0b2a99'\n",
            ),
            headers = headers,
            signed_headers = signed_headers,
        );
        let expected =
            "should have been\nREDACTED\n\nThe String-to-Sign should have been\nREDACTED\n";

        assert_eq!(
            REDACTOR.redact(&echoed.replace('\n', line_break)),
            expected.replace('\n', line_break)
        );
    }

    /// The view writes what replacing every match in place writes.
    #[rstest::rstest]
    #[case::clean("nothing to see here")]
    #[case::one("key sk-abcdefghijklmnopqrstuvwxyz rejected")]
    #[case::several("Bearer abcdefghijklmnop and AKIAABCDEFGHIJKLMNOP")]
    #[case::at_both_ends("sk-abcdefghijklmnopqrstuvwxyz sk-zyxwvutsrqponmlkjihgfedcba")]
    #[case::multibyte("ключ sk-abcdefghijklmnopqrstuvwxyz ✓")]
    fn the_view_writes_what_replacing_in_place_writes(#[case] input: &str) {
        let redactor = SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH);

        let found = redactor.find(input).unwrap();

        assert_eq!(found.to_string(), replaced(&redactor, input));
        assert_eq!(found.is_clean(), found.to_string() == input);
        assert_eq!(found.original(), input);
    }

    #[rstest::rstest]
    fn debugging_a_view_shows_only_the_redacted_text() {
        let redactor = SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH);

        let found = redactor.find("key sk-abcdefghijklmnopqrstuvwxyz").unwrap();

        assert_eq!(format!("{found:?}"), r#""key REDACTED""#);
    }

    #[rstest::rstest]
    fn a_clean_view_borrows_its_text() {
        let redactor = SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH);

        assert!(matches!(
            redactor.find("plain text").unwrap().into_cow(),
            Cow::Borrowed("plain text")
        ));
    }

    #[rstest::rstest]
    #[case::hostname("connecting to db-primary.internal", "connecting to REDACTED")]
    #[case::hostname_after_an_ellipsis(
        "Retrying...redis.internal:6379",
        "Retrying...REDACTED:6379"
    )]
    #[case::hostname_after_an_underscore("svc_db.internal", "svc_REDACTED")]
    #[case::hostname_opened_by_an_ip("10.0.0.1.db.internal", "REDACTED")]
    #[case::hostnames_side_by_side("a.local,b.corp c.lan", "REDACTED,REDACTED REDACTED")]
    #[case::ip_inside_a_run("v2.10.0.0.1-x", "v2.REDACTED-x")]
    #[case::public_hostname_is_kept(
        "call https://api.openai.com/v1",
        "call https://api.openai.com/v1"
    )]
    fn redacts_internal_details_from_the_start_of_their_run(
        #[case] input: &str,
        #[case] expected: &str,
    ) {
        let redactor = SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH);

        assert_eq!(redactor.try_redact_internal(input).unwrap(), expected);
    }

    #[rstest::rstest]
    #[case::dotted("a.", "a.")]
    #[case::hyphenated("a-", "a-")]
    #[case::almost_an_internal_suffix("a.lanx.", "a.lanx.")]
    #[case::ip_addresses("10.0.0.1.", "REDACTED.")]
    fn a_long_run_is_redacted_without_failing(#[case] piece: &str, #[case] redacted_piece: &str) {
        let redactor = SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH);

        assert_eq!(
            redactor.try_redact_internal(&piece.repeat(20_000)).unwrap(),
            redacted_piece.repeat(20_000)
        );
    }

    /// The patterns as every caller got them before the split: one alternation on the backtracking matcher.
    static JOINED: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
        let joined = secret_patterns(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH)
            .into_iter()
            .map(|(pattern, _)| pattern)
            .collect::<Vec<_>>()
            .join("|");
        Regex::new(&format!("(?i){joined}")).unwrap()
    });

    /// The redaction every caller got before the view and the split: each match of the alternation replaced in place.
    fn replaced(_: &SecretRedactor, input: &str) -> String {
        JOINED
            .try_replacen(input, 0, NoExpand(REDACTED))
            .unwrap()
            .into_owned()
    }

    /// Pieces of text near and inside every pattern's shape, so that random joins of them reach matches, near
    /// misses and matches that touch or overlap.
    const PIECES: &[&str] = &[
        "sk-",
        "abcdefghijklmnop",
        "ABCDEFGHIJKLMNOP",
        "0123456789",
        "Bearer ",
        "Basic ",
        "bearer\t",
        "AKIA",
        "ASIA",
        "akia",
        "Asia",
        "\\n",
        "\\u003e",
        "\\\"",
        "ya29.",
        "eyJ",
        "abc.def",
        ".",
        "-",
        "_",
        "=",
        "==",
        ":",
        ": ",
        "'",
        "\"",
        "{",
        "}",
        "[",
        "]",
        ",",
        " ",
        "\n",
        "?",
        "&",
        "api_key",
        "api-key",
        "x-api-key",
        "key=",
        "token=",
        "password",
        "passwd",
        "client_secret",
        "secret_key",
        "_secret",
        "authorization",
        "Authorization",
        "null",
        "None",
        "true",
        "***",
        "://",
        "user:pass@",
        "postgres",
        "https://host/a?sig=",
        "AIza",
        "dapi",
        "x-ak-",
        "litellm.api_key",
        "private_key",
        "-----BEGIN RSA PRIVATE KEY-----",
        "-----END RSA PRIVATE KEY-----",
        "master_key",
        "database_url",
        "access_token",
        "\"type\": \"service_account\"",
        "ключ",
        "✓",
        "\u{212A}",
        "\u{017F}",
        "pa\u{017F}\u{017F}word",
        "secret_\u{212A}ey",
        "x-api-\u{212A}ey: ",
        "@",
        "é",
        "ß",
        "٣",
        "?api_key=",
        "&key=",
        "&sig=",
        "db_password=",
        "x-amz-security-token:",
        "X-Amz-Security-Token=",
        "<Token-0>",
        "</Token-0>",
        "<CanonicalRequestBytes>",
        "</CanonicalRequestBytes>",
        "'POST\n/",
        "'GET\\n/",
        "'AWS4-HMAC-SHA256\n",
        "'AWS4-HMAC-SHA256\\n",
        "\nhost;x-amz-date\n",
        "\\nhost\\n",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'",
        "UNSIGNED-PAYLOAD'",
        "\\'",
        "20261222T072030Z\n20261222/us-west-2/s3/aws4_request\n",
        "<CanonicalRequest>",
        "</CanonicalRequest>",
        "<StringToSign>",
        "</StringToSignBytes>",
        "<SignatureProvided>",
        "</SignatureProvided>",
        "\nhost:h\n",
        "\\n\\nhost:h\\n",
        "x-amz-meta-note:it's",
        "'\n",
        "'\\\\n",
        "'GET\n/\n\n",
        "'GET\\\\n/\\\\n\\\\n",
        "\\\\n",
        "\\\\",
        "x-amz-date:",
        "here'\n",
        "my_header:",
        "\n\nhost;x-amz-meta-note\n",
        "STREAMING-UNSIGNED-PAYLOAD-TRAILER'",
    ];

    /// Compiling the patterns takes longer than matching, so the generated cases share one redactor.
    static REDACTOR: std::sync::LazyLock<SecretRedactor> =
        std::sync::LazyLock::new(|| SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH));

    fn text() -> impl proptest::strategy::Strategy<Value = String> {
        use proptest::prelude::*;
        let piece = prop_oneof![
            4 => proptest::sample::select(PIECES).prop_map(str::to_owned),
            1 => "[ -~]{0,12}",
        ];
        proptest::collection::vec(piece, 0..16).prop_map(|pieces| pieces.concat())
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig::with_cases(2048))]

        #[test]
        fn the_structured_view_matches_redacting_beside_the_key_on_any_text(
            key in proptest::option::of(proptest::sample::select(KEYS)),
            value in text(),
        ) {
            proptest::prop_assert_eq!(
                REDACTOR.find_structured(key, &value).unwrap().to_string(),
                replaced_beside_key(key, &value)
            );
        }

        #[test]
        fn the_view_matches_replacing_in_place_on_any_text(input in text()) {
            let redactor = &*REDACTOR;

            proptest::prop_assert_eq!(redactor.find(&input).unwrap().to_string(), replaced(redactor, &input));
        }
    }

    /// Field values and messages from the gateway's own logs, written by the perf harness against a mock provider.
    #[rstest::rstest]
    fn the_view_matches_replacing_in_place_on_logged_text() {
        let corpus: Vec<String> =
            serde_json::from_str(include_str!("../tests/data/log_corpus.json")).unwrap();
        let redactor = &*REDACTOR;

        for text in &corpus {
            assert_eq!(
                redactor.find(text).unwrap().to_string(),
                replaced(redactor, text),
                "{text}"
            );
        }
    }

    /// The structured view writes what redacting the value, and then the value beside its key, wrote before it.
    #[rstest::rstest]
    #[case::secret_value(Some("note"), "Bearer abcdefghijklmnop")]
    #[case::secret_key_name(Some("api_key"), "abcdefghij")]
    #[case::short_value_under_a_secret_key_name(Some("api_key"), "abc")]
    #[case::password_key_name(Some("db_password"), "hunter2")]
    #[case::empty_value_under_a_secret_key_name(Some("master_key"), "")]
    #[case::plain(Some("model"), "gpt-4o")]
    #[case::no_key(None, "plain text")]
    fn the_structured_view_writes_what_redacting_beside_the_key_wrote(
        #[case] key: Option<&str>,
        #[case] value: &str,
    ) {
        assert_eq!(
            REDACTOR.find_structured(key, value).unwrap().to_string(),
            replaced_beside_key(key, value)
        );
    }

    /// What redacting a value logged under a key wrote before the view.
    fn replaced_beside_key(key: Option<&str>, value: &str) -> String {
        let scrubbed = replaced(&REDACTOR, value);
        let Some(key) = key.filter(|_| scrubbed == value) else {
            return scrubbed;
        };
        let rendered = format!("'{key}': '{value}'");
        if replaced(&REDACTOR, &rendered) != rendered {
            REDACTED.to_owned()
        } else {
            value.to_owned()
        }
    }

    const KEYS: &[&str] = &[
        "model",
        "api_key",
        "x-api-key",
        "db_password",
        "client_secret",
        "authorization",
        "Authorization",
        "access_token",
        "litellm.openai_key",
        "private_key",
        "url",
        "messages",
        "",
    ];

    #[test]
    fn sk_threshold_follows_the_minimum_custom_key_length() {
        let redactor = SecretRedactor::new(8);
        assert_eq!(redactor.redact("sk-abcde"), REDACTED);
        assert_eq!(redactor.redact("sk-abcd"), "sk-abcd");
    }
}
