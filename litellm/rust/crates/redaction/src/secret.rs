use std::{borrow::Cow, fmt, ops::Range};

use fancy_regex::{NoExpand, Regex};

pub const REDACTED: &str = "REDACTED";

#[cfg(test)]
const DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH: usize = 16;

fn secret_patterns(minimum_custom_key_length: usize) -> String {
    let sk_suffix_length = minimum_custom_key_length.saturating_sub("sk-".len());
    [
        r"-----BEGIN[A-Z \-]*PRIVATE KEY-----[\s\S]*?-----END[A-Z \-]*PRIVATE KEY-----",
        r"\bya29\.[A-Za-z0-9_.~+/-]+",
        r#"(?:client_secret|azure_password|azure_username)\s+[^\s,'"})\]{}>]+"#,
        r"(?:AKIA|ASIA)[0-9A-Z]{16}",
        r"Bearer\s+[A-Za-z0-9\-._~+/]{10,}=*",
        r"Basic\s+[A-Za-z0-9+/]{10,}={0,2}",
        &format!(r"sk-[A-Za-z0-9\-_]{{{sk_suffix_length},}}"),
        r#"(?<=[?&])(?:api[_-]?key|\w*(?:token|password|passwd|client_secret|secret_key|_secret))=[^\s&'"]+"#,
        r#"(?:api[_-]?key)['"]?\s*[:=]\s*['"]?[^\s,'"})\]{}>]{8,}"#,
        r#"(?:x-api-key|api-key)['"]?\s*[:=]\s*['"]?[^\s,'"})\]{}>]+"#,
        r"x-ak-[A-Za-z0-9\-_]{20,}",
        r"AIza[0-9A-Za-z\-_]{35}",
        r#"(?<=[?&])key=[^\s&'"]{8,}"#,
        r#"(?:^|(?<=\W))\w*(?:password|passwd|client_secret|secret_key|_secret)['"]?\s*[:=]\s*['"]?[^\s,'"})\]{}>]+"#,
        r#"(?<=://)[^\s'":]{0,4096}:[^\s'"]{1,4096}(?=@)"#,
        r"dapi[0-9a-f]{32}",
        r#"litellm\.[A-Za-z0-9_]*_key['"]?\s*[:=]\s*['"]?[^\s,'"})\]{}>]+"#,
        r#"private_key['"]?\s*[:=]\s*['"]?(?:-----BEGIN[A-Z \-]*PRIVATE KEY-----[\s\S]*?-----END[A-Z \-]*PRIVATE KEY-----|[^\s,'"})\]{}>]+)"#,
        concat!(
            r"(?:master_key|xai_key|database_url|db_url|connection_string|",
            r"aws_secret_access_key|aws_session_token|aws_access_key_id|s3_secret_access_key|s3_access_key_id|",
            r"signing_key|encryption_key|",
            r"auth_token|access_token|refresh_token|authorization_token|",
            r"slack_webhook_url|webhook_url|",
            r"database_connection_string|",
            r"huggingface_token|jwt_secret)",
            r#"['"]?\s*[:=]\s*['"]?(?:(?:Bearer|Basic)\s+)?[^\s,'"})\]{}>]+"#,
        ),
        concat!(
            r#"\bauthorization['"]\s*[:=]\s*['"]?"#,
            r#"(?!(?:null|None|true|false)(?![^\s,'"})\]{}>])|(?:(?:Bearer|Basic)\s+)?[^\s,'"})\]{}>]*\*{3})"#,
            r#"(?:(?:Bearer|Basic)\s+)?[^\s,'"})\]{}>]+"#,
        ),
        r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*",
        r"(?<=[?&])sig=[A-Za-z0-9%+/=]+",
        r#"\{[^{}]*"type"\s*:\s*"service_account"[^{}]*(?:\{[^{}]*\}[^{}]*)*\}"#,
    ]
    .join("|")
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
    pattern: Regex,
    internal_pattern: Regex,
}

impl SecretRedactor {
    pub fn new(minimum_custom_key_length: usize) -> Self {
        let pattern = Regex::new(&format!(
            "(?i){}",
            secret_patterns(minimum_custom_key_length)
        ))
        .expect("secret redaction patterns compile");
        let internal_pattern = Regex::new(concat!(
            r#"(?i)/(?:etc|var|opt|usr|home|root|private|Users|tmp|mnt|srv)/[^\s'"\)\]}>,]+|"#,
            r#"[A-Za-z]:\\[^\s'"\)\]}>,]+|"#,
            r"\b(?:10(?:\.\d{1,3}){3}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}|",
            r"192\.168(?:\.\d{1,3}){2}|127(?:\.\d{1,3}){3})\b|",
            r"\b[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:internal|local|corp|lan|intra|private)\b",
        ))
        .expect("internal detail patterns compile");
        Self {
            pattern,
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
        let cuts = self
            .pattern
            .find_iter(value)
            .map(|found| found.map(|found| found.range()))
            .collect::<fancy_regex::Result<Vec<_>>>()?;
        Ok(Redacted::new(value, cuts))
    }

    pub fn try_redact_structured(
        &self,
        key: Option<&str>,
        value: &str,
    ) -> fancy_regex::Result<String> {
        let scrubbed = self.try_redact(value)?;
        if scrubbed != value || key.is_none() {
            return Ok(scrubbed.into_owned());
        }
        let rendered = format!("'{}': '{value}'", key.unwrap_or_default());
        Ok(if self.try_redact(&rendered)? != rendered {
            REDACTED.to_owned()
        } else {
            value.to_owned()
        })
    }

    pub fn try_redact_internal(&self, value: &str) -> fancy_regex::Result<String> {
        let without_traceback = value
            .split_once("Traceback (most recent call last):")
            .map_or(value, |(prefix, _)| prefix.trim_end());
        self.internal_pattern
            .try_replacen(&self.try_redact(without_traceback)?, 0, NoExpand(REDACTED))
            .map(|value| value.into_owned())
    }
}

#[cfg(test)]
mod tests {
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
    #[case::sas_signature("https://x.blob/a?sv=1&sig=abc%2B=", "https://x.blob/a?sv=1&REDACTED")]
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

    /// The redaction every caller got before the view: each match replaced in place.
    fn replaced(redactor: &SecretRedactor, input: &str) -> String {
        redactor
            .pattern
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

    #[test]
    fn sk_threshold_follows_the_minimum_custom_key_length() {
        let redactor = SecretRedactor::new(8);
        assert_eq!(redactor.redact("sk-abcde"), REDACTED);
        assert_eq!(redactor.redact("sk-abcd"), "sk-abcd");
    }
}
