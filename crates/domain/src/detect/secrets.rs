//! Secret detection: vendor token formats, private key blocks, credentials in URLs and
//! assignments, and high-entropy strings (the categories of the old `detect-secrets` plugin
//! set that §8.20.11 names).

use std::ops::Range;
use std::sync::LazyLock;

use base64::Engine as _;
use base64::alphabet;
use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig};
use regex::{Regex, RegexSet};

pub use super::mask;
use super::{Finding, Normalized, resolve, shannon_entropy};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SecretKind {
    AwsAccessKey,
    AwsSecretKey,
    AzureStorageKey,
    GcpApiKey,
    GcpOauthToken,
    GithubToken,
    GitlabToken,
    SlackToken,
    SlackWebhook,
    StripeKey,
    Jwt,
    PrivateKey,
    BasicAuthUrl,
    OpenAiKey,
    NpmToken,
    PypiToken,
    SendGridKey,
    MailchimpKey,
    TwilioKey,
    DiscordBotToken,
    TelegramBotToken,
    SquareToken,
    Artifactory,
    Cloudant,
    IbmCloudIam,
    IbmCosHmac,
    Softlayer,
    Keyword,
    HighEntropyBase64,
    HighEntropyHex,
    /// The rule set failed to compile, so the whole input is treated as secret.
    RuleSetUnavailable,
}

persisted_names!(SecretKind, as_str, {
    AwsAccessKey => "aws_access_key",
    AwsSecretKey => "aws_secret_key",
    AzureStorageKey => "azure_storage_key",
    GcpApiKey => "gcp_api_key",
    GcpOauthToken => "gcp_oauth_token",
    GithubToken => "github_token",
    GitlabToken => "gitlab_token",
    SlackToken => "slack_token",
    SlackWebhook => "slack_webhook",
    StripeKey => "stripe_key",
    Jwt => "jwt",
    PrivateKey => "private_key",
    BasicAuthUrl => "basic_auth_url",
    OpenAiKey => "openai_key",
    NpmToken => "npm_token",
    PypiToken => "pypi_token",
    SendGridKey => "sendgrid_key",
    MailchimpKey => "mailchimp_key",
    TwilioKey => "twilio_key",
    DiscordBotToken => "discord_bot_token",
    TelegramBotToken => "telegram_bot_token",
    SquareToken => "square_token",
    Artifactory => "artifactory",
    Cloudant => "cloudant",
    IbmCloudIam => "ibm_cloud_iam",
    IbmCosHmac => "ibm_cos_hmac",
    Softlayer => "softlayer",
    Keyword => "keyword",
    HighEntropyBase64 => "high_entropy_base64",
    HighEntropyHex => "high_entropy_hex",
    RuleSetUnavailable => "rule_set_unavailable",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScanOptions {
    /// Also decode base64-looking spans and scan what they decode to.
    pub decode_base64: bool,
}

impl Default for ScanOptions {
    fn default() -> ScanOptions {
        ScanOptions {
            decode_base64: true,
        }
    }
}

/// Minimum entropy (bits per byte) of a 32+ character base64 candidate. A dashed UUID cannot
/// reach it (its alphabet has 17 symbols, at most 4.09 bits) and random keys exceed it.
pub const BASE64_ENTROPY_BITS: f64 = 4.2;
pub const HEX_ENTROPY_BITS: f64 = 3.0;
pub const KEYWORD_VALUE_ENTROPY_BITS: f64 = 3.0;
const MAX_DECODED_SPAN: usize = 64 * 1024;

struct Rule {
    kind: SecretKind,
    pattern: &'static str,
    group: usize,
    min_entropy: Option<f64>,
}

const fn rule(kind: SecretKind, pattern: &'static str) -> Rule {
    Rule {
        kind,
        pattern,
        group: 0,
        min_entropy: None,
    }
}

const fn grouped(kind: SecretKind, pattern: &'static str, min_entropy: Option<f64>) -> Rule {
    Rule {
        kind,
        pattern,
        group: 1,
        min_entropy,
    }
}

/// Order is priority: of two overlapping findings the earlier rule wins.
static RULES: [Rule; 30] = [
    rule(
        SecretKind::AwsAccessKey,
        r"(?-u:\b)(?:AKIA|ASIA|AGPA|AIDA|AROA|AIPA|ANPA|ANVA|ABIA|ACCA)[0-9A-Z]{16}(?-u:\b)",
    ),
    grouped(
        SecretKind::AwsSecretKey,
        r#"(?i)aws[\w\-]{0,20}secret[\w\-]{0,20}\s*[:=]\s*["']?([A-Za-z0-9/+=]{40,})"#,
        None,
    ),
    grouped(
        SecretKind::AzureStorageKey,
        r#"(?i)(?:AccountKey|SharedAccessKey|storage[_\-]?account[_\-]?key)\s*[:=]\s*["']?([A-Za-z0-9+/]{43,}={0,2})"#,
        None,
    ),
    rule(SecretKind::GcpApiKey, r"(?-u:\b)AIza[0-9A-Za-z_\-]{35}"),
    rule(
        SecretKind::GcpOauthToken,
        r"(?-u:\b)ya29\.[0-9A-Za-z_\-]{20,}",
    ),
    rule(
        SecretKind::GithubToken,
        r"(?-u:\b)(?:gh[pousr]_[A-Za-z0-9]{36,255}|github_pat_[A-Za-z0-9_]{22,255})",
    ),
    rule(
        SecretKind::GitlabToken,
        r"(?-u:\b)gl(?:pat|ptt|rt|dt)-[0-9A-Za-z_\-]{20,}",
    ),
    rule(
        SecretKind::SlackToken,
        r"(?-u:\b)(?:xox[abposr]|xapp)-[0-9A-Za-z\-]{10,}",
    ),
    rule(
        SecretKind::SlackWebhook,
        r"https://hooks\.slack\.com/services/T[A-Z0-9]+/B[A-Z0-9]+/[A-Za-z0-9]+",
    ),
    rule(
        SecretKind::StripeKey,
        r"(?-u:\b)[rs]k_(?:live|test)_[0-9A-Za-z]{24,}",
    ),
    rule(
        SecretKind::Jwt,
        r"(?-u:\b)eyJ[A-Za-z0-9_\-]{5,}\.eyJ[A-Za-z0-9_\-]{5,}\.[A-Za-z0-9_\-]{10,}",
    ),
    grouped(
        SecretKind::BasicAuthUrl,
        r"[A-Za-z][A-Za-z0-9+.\-]*://[^\s:@/]+:([^\s@/]{3,})@",
        None,
    ),
    rule(SecretKind::OpenAiKey, r"(?-u:\b)sk-[A-Za-z0-9_\-]{20,}"),
    rule(SecretKind::NpmToken, r"(?-u:\b)npm_[A-Za-z0-9]{36}"),
    rule(
        SecretKind::PypiToken,
        r"(?-u:\b)pypi-AgEIcHlwaS5vcmc[A-Za-z0-9_\-]{50,}",
    ),
    rule(
        SecretKind::SendGridKey,
        r"(?-u:\b)SG\.[A-Za-z0-9_\-]{22}\.[A-Za-z0-9_\-]{43}",
    ),
    rule(
        SecretKind::MailchimpKey,
        r"(?-u:\b)[0-9a-f]{32}-us[0-9]{1,2}(?-u:\b)",
    ),
    rule(SecretKind::TwilioKey, r"(?-u:\b)SK[0-9a-fA-F]{32}(?-u:\b)"),
    rule(
        SecretKind::DiscordBotToken,
        r"(?-u:\b)[MNO][A-Za-z0-9_\-]{23,25}\.[A-Za-z0-9_\-]{6}\.[A-Za-z0-9_\-]{27,38}",
    ),
    rule(
        SecretKind::TelegramBotToken,
        r"(?-u:\b)[0-9]{8,10}:[A-Za-z0-9_\-]{35}(?-u:\b)",
    ),
    rule(
        SecretKind::SquareToken,
        r"(?-u:\b)sq0(?:atp|csp)-[0-9A-Za-z_\-]{22,43}",
    ),
    rule(
        SecretKind::Artifactory,
        r"(?-u:\b)(?:AKC[A-Za-z0-9]{10,}|AP[0-9A-F][A-Za-z0-9]{8,})",
    ),
    grouped(
        SecretKind::Cloudant,
        r#"(?i)cloudant[\w\-]{0,20}(?:pass(?:word)?|api[_\-]?key|secret)\s*[:=]\s*["']?([A-Za-z0-9]{24,64})"#,
        None,
    ),
    grouped(
        SecretKind::IbmCloudIam,
        r#"(?i)(?:ibm|iam|cloud)[\w\-]{0,20}(?:api[_\-]?key|pwd|password|token)\s*[:=]\s*["']?([A-Za-z0-9_\-]{44})(?:[^A-Za-z0-9_\-]|$)"#,
        None,
    ),
    grouped(
        SecretKind::IbmCosHmac,
        r#"(?i)(?:ibm|cos|cloud[_\-]?object)[\w\-]{0,20}secret[_\-]?access[_\-]?key\s*[:=]\s*["']?([0-9a-f]{48})"#,
        None,
    ),
    grouped(
        SecretKind::Softlayer,
        r#"(?i)(?:softlayer|sl)[_\-]?(?:api)?[_\-]?(?:key|pwd|password|pass|token)[\w\-]{0,25}\s*[:=]\s*["']?([a-z0-9]{64})"#,
        None,
    ),
    grouped(
        SecretKind::Keyword,
        r#"(?i)(?:password|passwd|pwd|secret|api[_\-]?key|access[_\-]?token|auth[_\-]?token)["']?\s*[:=]\s*["']?([^\s"']{8,})"#,
        Some(KEYWORD_VALUE_ENTROPY_BITS),
    ),
    Rule {
        kind: SecretKind::HighEntropyBase64,
        pattern: r"[A-Za-z0-9+/_\-]{32,}={0,2}",
        group: 0,
        min_entropy: Some(BASE64_ENTROPY_BITS),
    },
    Rule {
        kind: SecretKind::HighEntropyHex,
        pattern: r"(?-u:\b)[0-9A-Fa-f]{32,}(?-u:\b)",
        group: 0,
        min_entropy: Some(HEX_ENTROPY_BITS),
    },
    rule(SecretKind::PrivateKey, PRIVATE_KEY_HEADER),
];

const PRIVATE_KEY_HEADER: &str = r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----";
const PRIVATE_KEY_FOOTER: &str = r"-----END (?:[A-Z0-9]+ )*PRIVATE KEY-----";
const BASE64_SPAN: &str = r"[A-Za-z0-9+/]{24,}={0,2}";

struct Compiled {
    kind: SecretKind,
    re: Regex,
    group: usize,
    min_entropy: Option<f64>,
}

struct RuleSet {
    prefilter: RegexSet,
    rules: Vec<Compiled>,
    private_key_footer: Regex,
    base64_span: Regex,
}

fn build() -> Result<RuleSet, regex::Error> {
    let prefilter = RegexSet::new(RULES.iter().map(|r| r.pattern))?;
    let rules = RULES
        .iter()
        .map(|r| {
            Regex::new(r.pattern).map(|re| Compiled {
                kind: r.kind,
                re,
                group: r.group,
                min_entropy: r.min_entropy,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(RuleSet {
        prefilter,
        rules,
        private_key_footer: Regex::new(PRIVATE_KEY_FOOTER)?,
        base64_span: Regex::new(BASE64_SPAN)?,
    })
}

static COMPILED: LazyLock<Result<RuleSet, regex::Error>> = LazyLock::new(build);

const BASE64: GeneralPurpose = GeneralPurpose::new(
    &alphabet::STANDARD,
    GeneralPurposeConfig::new()
        .with_decode_padding_mode(DecodePaddingMode::Indifferent)
        .with_decode_allow_trailing_bits(true),
);

pub fn scan(text: &str) -> Vec<Finding<SecretKind>> {
    scan_with(text, ScanOptions::default())
}

pub fn scan_with(text: &str, options: ScanOptions) -> Vec<Finding<SecretKind>> {
    let Ok(rules) = &*COMPILED else {
        return unavailable(text);
    };
    let normalized = Normalized::new(text, false);
    let found = scan_normalized(&normalized.text, rules, options.decode_base64);
    resolve(found)
        .into_iter()
        .map(|f| Finding {
            kind: f.kind,
            range: normalized.original(f.range),
        })
        .collect()
}

fn unavailable(text: &str) -> Vec<Finding<SecretKind>> {
    if text.is_empty() {
        return Vec::new();
    }
    vec![Finding {
        kind: SecretKind::RuleSetUnavailable,
        range: 0..text.len(),
    }]
}

/// Decoded findings come first so that, on an identical span, the decoded secret kind wins
/// over the generic high-entropy kind.
fn scan_normalized(text: &str, rules: &RuleSet, decode: bool) -> Vec<Finding<SecretKind>> {
    let mut found = if decode {
        decoded_findings(text, rules)
    } else {
        Vec::new()
    };
    for index in rules.prefilter.matches(text).iter() {
        let Some(rule) = rules.rules.get(index) else {
            continue;
        };
        if rule.kind == SecretKind::PrivateKey {
            found.extend(private_key_blocks(text, rule, &rules.private_key_footer));
            continue;
        }
        for caps in rule.re.captures_iter(text) {
            let Some(m) = caps.get(rule.group) else {
                continue;
            };
            if rule
                .min_entropy
                .is_some_and(|min| shannon_entropy(m.as_str()) < min)
            {
                continue;
            }
            found.push(Finding {
                kind: rule.kind,
                range: m.range(),
            });
        }
    }
    found
}

/// A header followed by its footer is one finding spanning the block. Without a footer the
/// finding covers the header and the base64 lines that follow it. Footer search runs once per
/// block and stops for good as soon as one search finds none, so the scan stays linear.
fn private_key_blocks(text: &str, header: &Compiled, footer: &Regex) -> Vec<Finding<SecretKind>> {
    let mut out = Vec::new();
    let mut cursor = 0;
    let mut footer_missing = false;
    for h in header.re.find_iter(text) {
        if h.start() < cursor {
            continue;
        }
        let end = match footer_end(text, h.end(), footer, footer_missing) {
            Some(end) => end,
            None => {
                footer_missing = true;
                base64_lines_end(text, h.end())
            }
        };
        out.push(Finding {
            kind: SecretKind::PrivateKey,
            range: h.start()..end,
        });
        cursor = end;
    }
    out
}

fn footer_end(text: &str, from: usize, footer: &Regex, known_missing: bool) -> Option<usize> {
    if known_missing {
        return None;
    }
    let rest = text.get(from..)?;
    footer.find(rest).map(|m| from + m.end())
}

fn base64_lines_end(text: &str, from: usize) -> usize {
    let Some(rest) = text.get(from..) else {
        return from;
    };
    let run = rest
        .char_indices()
        .find(|(_, c)| !(c.is_ascii_alphanumeric() || matches!(c, '+' | '/' | '=' | '\n' | '\r')))
        .map_or(rest.len(), |(i, _)| i);
    from + run
}

/// Base64 spans are decoded one level deep; a span whose decoded text contains any secret is
/// reported as that secret over the encoded span.
fn decoded_findings(text: &str, rules: &RuleSet) -> Vec<Finding<SecretKind>> {
    rules
        .base64_span
        .find_iter(text)
        .filter(|m| m.len() <= MAX_DECODED_SPAN)
        .filter_map(|m| {
            let bytes = BASE64.decode(m.as_str()).ok()?;
            let decoded = String::from_utf8(bytes).ok()?;
            let inner = scan_normalized(&decoded, rules, false);
            let first = resolve(inner).into_iter().next()?;
            Some(Finding {
                kind: first.kind,
                range: Range {
                    start: m.start(),
                    end: m.end(),
                },
            })
        })
        .collect()
}
