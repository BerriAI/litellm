use fancy_regex::{NoExpand, Regex};

pub const REDACTED: &str = "REDACTED";

pub const DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH: usize = 16;

/// Failure to compile or apply a redaction pattern.
#[derive(Debug, thiserror::Error)]
#[error("secret redaction pattern failed")]
pub struct RedactionError(#[from] fancy_regex::Error);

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
        r#"(?<=://)[^\s'"/@]{1,4096}(?=@)"#,
        r"dapi[0-9a-f]{32}",
        r#"litellm\.[A-Za-z0-9_]*_key['"]?\s*[:=]\s*['"]?[^\s,'"})\]{}>]+"#,
        r#"private_key['"]?\s*[:=]\s*['"]?(?:-----BEGIN[A-Z \-]*PRIVATE KEY-----[\s\S]*?-----END[A-Z \-]*PRIVATE KEY-----|[^\s,'"})\]{}>]+)"#,
        concat!(
            r"(?:master_key|xai_key|database_url|db_url|connection_string|",
            r"aws_secret_access_key|aws_session_token|aws_access_key_id|s3_secret_access_key|s3_access_key_id|",
            r"signing_key|encryption_key|",
            r"auth_token|access_token|refresh_token|",
            r"slack_webhook_url|webhook_url|",
            r"database_connection_string|",
            r"huggingface_token|jwt_secret)",
            r#"['"]?\s*[:=]\s*['"]?[^\s,'"})\]{}>]+"#,
        ),
        r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*",
        r"(?<=[?&])sig=[A-Za-z0-9%+/=]+",
        r#"\{[^{}]*"type"\s*:\s*"service_account"[^{}]*(?:\{[^{}]*\}[^{}]*)*\}"#,
    ]
    .join("|")
}

/// Key names whose values are secrets regardless of their content, matched against the key
/// lowercased with `_` folded to `-`: names containing a credential word, names that are or end
/// in a credential noun, and any `*-key`. Plural `*-tokens` count fields are exempt (see
/// `is_token_count`). `(?s)` lets `.` cross line breaks, so a key with an embedded newline
/// cannot slip past the anchors.
const SENSITIVE_KEY_PATTERN: &str = concat!(
    r"(?s)^(?:.*(?:api-?key|secret|password|passwd|credential|private-key|access-token|",
    r"refresh-token|id-token|auth-token|bearer).*|",
    r"(?:.*-)?(?:token|authorization|cookie|dsn|connection-string|database-url|db-url|",
    r"webhook-url|master-key|azure-username|aws-access-key-id|s3-access-key-id)|",
    r".*-key)$",
);

/// Words of usage-count and rate-limit field names (`cache_read_input_tokens`,
/// `x-ratelimit-remaining-tokens`). A plural `*-tokens` name is a count only when every word
/// before `tokens` is one of these.
const TOKEN_COUNT_WORDS: [&str; 32] = [
    "prompt",
    "completion",
    "total",
    "max",
    "min",
    "num",
    "cached",
    "cache",
    "read",
    "write",
    "creation",
    "input",
    "output",
    "reasoning",
    "thinking",
    "thoughts",
    "audio",
    "image",
    "text",
    "video",
    "accepted",
    "rejected",
    "prediction",
    "candidates",
    "tool",
    "use",
    "context",
    "billed",
    "x",
    "ratelimit",
    "remaining",
    "limit",
];

/// `tokens` or `*-tokens` made only of usage-count words (`prompt-tokens`). Every other
/// plural is matched in its singular form, where `*-token` is sensitive, so it fails closed
/// (`session-tokens`, `api-tokens`, `github-tokens`). The singular rule alone cannot tell
/// counts apart, since `prompt-token` matches it as well as `session-token`.
fn is_token_count(normalized: &str) -> bool {
    match normalized.strip_suffix("tokens") {
        Some("") => true,
        Some(prefix) => prefix.strip_suffix('-').is_some_and(|words| {
            words
                .split('-')
                .all(|word| TOKEN_COUNT_WORDS.contains(&word))
        }),
        None => false,
    }
}

#[derive(Clone, Debug)]
pub struct SecretRedactor {
    pattern: Regex,
    sensitive_key: Regex,
    internal_pattern: Regex,
}

impl SecretRedactor {
    pub fn new(minimum_custom_key_length: usize) -> Result<Self, RedactionError> {
        let pattern = Regex::new(&format!(
            "(?i){}",
            secret_patterns(minimum_custom_key_length)
        ))?;
        let internal_pattern = Regex::new(concat!(
            r#"(?i)/(?:etc|var|opt|usr|home|root|private|Users|tmp|mnt|srv)/[^\s'"\)\]}>,]+|"#,
            r#"[A-Za-z]:\\[^\s'"\)\]}>,]+|"#,
            r"\b(?:10(?:\.\d{1,3}){3}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}|",
            r"192\.168(?:\.\d{1,3}){2}|127(?:\.\d{1,3}){3})\b|",
            r"\b[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:internal|local|corp|lan|intra|private)\b",
        ))?;
        let sensitive_key = Regex::new(SENSITIVE_KEY_PATTERN)?;
        Ok(Self {
            pattern,
            sensitive_key,
            internal_pattern,
        })
    }

    /// Redacts known secret shapes in `value`. Fails closed: when the pattern engine errors
    /// (for example by exceeding its backtrack limit) the whole value becomes `REDACTED`
    /// rather than passing through unredacted. Use `try_redact` to observe the error.
    pub fn redact(&self, value: &str) -> String {
        self.try_redact(value)
            .unwrap_or_else(|_| REDACTED.to_owned())
    }

    pub fn try_redact(&self, value: &str) -> Result<String, RedactionError> {
        Ok(self
            .pattern
            .try_replacen(value, 0, NoExpand(REDACTED))?
            .into_owned())
    }

    pub fn try_redact_structured(
        &self,
        key: Option<&str>,
        value: &str,
    ) -> Result<String, RedactionError> {
        if let Some(key) = key
            && self.is_sensitive_key(key)?
        {
            return Ok(REDACTED.to_owned());
        }
        self.try_redact(value)
    }

    fn is_sensitive_key(&self, key: &str) -> Result<bool, RedactionError> {
        let normalized = key.to_ascii_lowercase().replace('_', "-");
        if is_token_count(&normalized) {
            return Ok(false);
        }
        // Any other plural is judged by its singular: `session-tokens` as `session-token`.
        let singular = match normalized.strip_suffix("tokens") {
            Some(prefix) => format!("{prefix}token"),
            None => normalized,
        };
        Ok(self.sensitive_key.is_match(&singular)?)
    }

    pub fn try_redact_internal(&self, value: &str) -> Result<String, RedactionError> {
        Ok(self
            .internal_pattern
            .try_replacen(&self.try_redact(value)?, 0, NoExpand(REDACTED))?
            .into_owned())
    }
}
