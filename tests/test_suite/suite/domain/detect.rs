use std::time::{Duration, Instant};

use base64::Engine as _;
use litellm_domain::detect::code::{canonical_language, contains_language, fenced_blocks};
use litellm_domain::detect::pii::{self, PiiEntity};
use litellm_domain::detect::secrets::{
    BASE64_ENTROPY_BITS, ScanOptions, SecretKind, scan, scan_with,
};
use litellm_domain::detect::words::{MatchMode, matcher};
use litellm_domain::detect::{Finding, REDACTED, mask};

struct Sample {
    text: String,
    secret: String,
}

fn whole(text: String) -> Sample {
    Sample {
        secret: text.clone(),
        text,
    }
}

fn captured(text: String, secret: &str) -> Sample {
    Sample {
        text,
        secret: secret.to_owned(),
    }
}

fn rep(unit: &str, times: usize) -> String {
    unit.repeat(times)
}

fn head(s: String, n: usize) -> String {
    s.chars().take(n).collect()
}

/// An exhaustive match: a new `SecretKind` variant fails to compile until it has a sample.
fn sample(kind: SecretKind) -> Option<Sample> {
    let aws_secret = rep("A1b2C3d4E5", 4);
    let azure = rep("Ab1+", 22);
    let pem_body = "MIIBOgIBAAJBAKj34GkxFhD90vcNLYLInFEX6Ppy1tPf9Cnzj4p4WGeKLs1Pt8Qu";
    Some(match kind {
        SecretKind::AwsAccessKey => whole(format!("{}{}", "AKIA", "ABCDEFGH12345678")),
        SecretKind::AwsSecretKey => {
            captured(format!("aws_secret_access_key = {aws_secret}"), &aws_secret)
        }
        SecretKind::AzureStorageKey => {
            captured(format!("AccountKey={azure}=="), &format!("{azure}=="))
        }
        SecretKind::GcpApiKey => whole(format!(
            "{}{}{}",
            "AI",
            "za",
            head(rep("a1B2c3D4e5", 4), 35)
        )),
        SecretKind::GcpOauthToken => whole(format!("{}{}{}", "ya", "29.", rep("a1B2c3D4e5", 3))),
        SecretKind::GithubToken => whole(format!("{}{}{}", "gh", "p_", rep("a1B2c3", 6))),
        SecretKind::GitlabToken => whole(format!("{}{}{}", "gl", "pat-", "a1B2c3d4E5f6G7h8I9j0")),
        SecretKind::SlackToken => whole(format!("{}{}{}", "xo", "xb-", "1234567890-abcdefghij")),
        SecretKind::SlackWebhook => whole(format!(
            "{}{}",
            "https://hooks.slack.com/services/", "T0AAAAAAA/B0BBBBBBB/x1y2z3w4v5u6"
        )),
        SecretKind::StripeKey => whole(format!("{}{}{}", "sk", "_live_", rep("a1B2c3", 4))),
        SecretKind::Jwt => whole(format!(
            "{}{}{}",
            "eyJhbGciOiJIUzI1NiJ9", ".eyJzdWIiOiIxMjM0NTY3ODkwIn0", ".abcdefghij1234"
        )),
        SecretKind::PrivateKey => whole(format!(
            "-----BEGIN RSA PRIVATE KEY-----\n{pem_body}\n{pem_body}\n-----END RSA PRIVATE KEY-----"
        )),
        SecretKind::BasicAuthUrl => captured(
            "postgres://admin:s3cretPass@db.example.com/app".to_owned(),
            "s3cretPass",
        ),
        SecretKind::OpenAiKey => whole(format!("{}{}{}", "s", "k-", rep("a1B2c3D4", 6))),
        SecretKind::NpmToken => whole(format!("{}{}{}", "np", "m_", rep("a1B2c3", 6))),
        SecretKind::PypiToken => whole(format!(
            "{}{}",
            "pypi-AgEIcHlwaS5vcmc",
            rep("a1B2c3D4e5", 5)
        )),
        SecretKind::SendGridKey => whole(format!(
            "{}{}{}.{}",
            "S",
            "G.",
            head(rep("a1B2c3", 4), 22),
            head(rep("d4E5f6G7h8", 5), 43)
        )),
        SecretKind::MailchimpKey => whole(format!("{}-us12", rep("0123456789abcdef", 2))),
        SecretKind::TwilioKey => whole(format!("{}{}{}", "S", "K", rep("0123456789abcdef", 2))),
        SecretKind::DiscordBotToken => whole(format!(
            "M{}.a1B2c3.{}",
            head(rep("a1B2c3D4e5", 3), 23),
            head(rep("d4E5f6G7h8", 3), 27)
        )),
        SecretKind::TelegramBotToken => {
            whole(format!("123456789:{}", head(rep("a1B2c3D4e5", 4), 35)))
        }
        SecretKind::SquareToken => whole(format!(
            "{}{}{}",
            "sq0",
            "atp-",
            head(rep("a1B2c3D4e5", 3), 22)
        )),
        SecretKind::Artifactory => whole(format!("{}{}", "AKC", "a1B2c3D4e5F6")),
        SecretKind::Cloudant => {
            let value = rep("a1B2c3D4", 4);
            captured(format!("cloudant_password = {value}"), &value)
        }
        SecretKind::IbmCloudIam => {
            let value = head(rep("a1B2c3D4e5", 5), 44);
            captured(format!("ibm_cloud_api_key = {value}"), &value)
        }
        SecretKind::IbmCosHmac => {
            let value = rep("0123456789abcdef", 3);
            captured(format!("cos_secret_access_key = {value}"), &value)
        }
        SecretKind::Softlayer => {
            let value = rep("a1b2c3d4", 8);
            captured(format!("softlayer_api_key = {value}"), &value)
        }
        SecretKind::Keyword => captured("password: Tr0ub4dor&3xYz".to_owned(), "Tr0ub4dor&3xYz"),
        SecretKind::HighEntropyBase64 => {
            whole("qZ8xLm3Vb7Nc2PdR9kYtW5uHj1GfS6aEoX4iBnKe".to_owned())
        }
        SecretKind::HighEntropyHex => whole("3f2a9c4e1b7d805a6c3e2f19d4b8a7c06e5f1d23".to_owned()),
        SecretKind::RuleSetUnavailable => return None,
    })
}

fn assert_category_is_found_and_masked(kind: SecretKind) {
    let s = sample(kind).unwrap();
    let text = format!("before {} after", s.text);
    let findings = scan(&text);
    assert!(
        findings.iter().any(|f| f.kind == kind),
        "{kind:?} not found in {findings:?}"
    );
    assert!(
        !findings
            .iter()
            .any(|f| f.kind == SecretKind::RuleSetUnavailable),
        "{kind:?}: the rule set must compile"
    );
    let masked = mask(&text, &findings);
    assert!(!masked.contains(&s.secret), "{kind:?} left in {masked}");
    assert!(masked.starts_with("before "), "{kind:?}: {masked}");
    assert!(masked.ends_with(" after"), "{kind:?}: {masked}");
}

/// One test per category so a mutation in one rule is attributed to its own test name.
macro_rules! secret_category_tests {
    ($($test:ident => $kind:ident),+ $(,)?) => {
        const ALL_KINDS: [SecretKind; 31] = [$(SecretKind::$kind,)+ SecretKind::RuleSetUnavailable];
        $(
            #[test]
            fn $test() {
                assert_category_is_found_and_masked(SecretKind::$kind);
            }
        )+
    };
}

secret_category_tests! {
    secret_category_aws_access_key => AwsAccessKey,
    secret_category_aws_secret_key => AwsSecretKey,
    secret_category_azure_storage_key => AzureStorageKey,
    secret_category_gcp_api_key => GcpApiKey,
    secret_category_gcp_oauth_token => GcpOauthToken,
    secret_category_github_token => GithubToken,
    secret_category_gitlab_token => GitlabToken,
    secret_category_slack_token => SlackToken,
    secret_category_slack_webhook => SlackWebhook,
    secret_category_stripe_key => StripeKey,
    secret_category_jwt => Jwt,
    secret_category_private_key => PrivateKey,
    secret_category_basic_auth_url => BasicAuthUrl,
    secret_category_openai_key => OpenAiKey,
    secret_category_npm_token => NpmToken,
    secret_category_pypi_token => PypiToken,
    secret_category_sendgrid_key => SendGridKey,
    secret_category_mailchimp_key => MailchimpKey,
    secret_category_twilio_key => TwilioKey,
    secret_category_discord_bot_token => DiscordBotToken,
    secret_category_telegram_bot_token => TelegramBotToken,
    secret_category_square_token => SquareToken,
    secret_category_artifactory => Artifactory,
    secret_category_cloudant => Cloudant,
    secret_category_ibm_cloud_iam => IbmCloudIam,
    secret_category_ibm_cos_hmac => IbmCosHmac,
    secret_category_softlayer => Softlayer,
    secret_category_keyword => Keyword,
    secret_category_high_entropy_base64 => HighEntropyBase64,
    secret_category_high_entropy_hex => HighEntropyHex,
}

#[test]
fn secret_kind_names_roundtrip() {
    for kind in ALL_KINDS {
        assert_eq!(kind.as_str().parse::<SecretKind>().unwrap(), kind);
    }
}

#[test]
fn secrets_do_not_flag_ordinary_prose_and_uuids() {
    let clean = [
        "The quick brown fox jumps over the lazy dog while discussing internationalization.",
        "internationalization-and-localization-considerations-matter-for-global-products",
        "123e4567-e89b-12d3-a456-426614174000",
        "request 0b8f1c52-7a3e-4d1f-9c66-2f4a8e5d7b10 finished in 340 ms",
        "Set the token limit: 4096 and the password policy to strict.",
        "See https://example.com/docs/getting-started/installation for details.",
        "version 1.2.3-beta.4 shipped on 2026-11-06",
    ];
    for text in clean {
        assert_eq!(scan(text), Vec::new(), "false positive in {text:?}");
    }
    const {
        assert!(
            BASE64_ENTROPY_BITS > 4.09,
            "a UUID alphabet cannot reach the threshold"
        )
    };
}

#[test]
fn mask_preserves_surrounding_text_and_offsets() {
    let key = format!("{}{}", "AKIA", "ABCDEFGH12345678");
    let text = format!("é中文 {key} and {key}!");
    let findings = scan(&text);
    assert_eq!(findings.len(), 2);
    for f in &findings {
        assert_eq!(&text[f.range.clone()], key);
        assert_eq!(f.kind, SecretKind::AwsAccessKey);
    }
    assert_eq!(
        mask(&text, &findings),
        format!("é中文 {REDACTED} and {REDACTED}!")
    );
    let none: [Finding<SecretKind>; 0] = [];
    assert_eq!(mask("no secrets here", &none), "no secrets here");
}

#[test]
fn mask_redacts_everything_when_a_range_is_not_a_valid_slice() {
    let bad = [Finding {
        kind: SecretKind::Keyword,
        range: 1..2,
    }];
    assert_eq!(mask("é-é", &bad), REDACTED);
    let out_of_bounds = [Finding {
        kind: SecretKind::Keyword,
        range: 2..99,
    }];
    assert_eq!(mask("short", &out_of_bounds), REDACTED);
}

#[test]
fn overlapping_findings_are_masked_once() {
    let findings = [
        Finding {
            kind: SecretKind::Keyword,
            range: 3..9,
        },
        Finding {
            kind: SecretKind::Jwt,
            range: 6..12,
        },
    ];
    assert_eq!(
        mask("abcdefghijklmno", &findings),
        format!("abc{REDACTED}mno")
    );
}

#[test]
fn unicode_homoglyph_and_zero_width_variants_are_normalized_before_scan() {
    let tail = "ABCDEFGH12345678";
    let variants = [
        format!("AK\u{200B}IA{tail}"),
        format!("A\u{200D}K\u{2060}I\u{FEFF}A{tail}"),
        format!("AK\u{0301}IA{tail}"),
        format!("\u{FF21}\u{FF2B}\u{FF29}\u{FF21}{tail}"),
        format!(
            "AKIA{}12345678",
            "\u{FF21}\u{FF22}\u{FF23}\u{FF24}\u{FF25}\u{FF26}\u{FF27}\u{FF28}"
        ),
    ];
    for variant in variants {
        let text = format!("é {variant} é");
        let findings = scan(&text);
        assert_eq!(findings.len(), 1, "{variant:?}: {findings:?}");
        assert_eq!(findings[0].kind, SecretKind::AwsAccessKey);
        assert_eq!(
            &text[findings[0].range.clone()],
            variant,
            "range must map to the original"
        );
    }
    let github = format!("g\u{200D}h\u{200C}p_{}", rep("a1B2c3", 6));
    assert!(
        scan(&github)
            .iter()
            .any(|f| f.kind == SecretKind::GithubToken)
    );
}

#[test]
fn base64_wrapped_secret_is_found_when_decode_enabled() {
    let key = format!("{}{}", "AKIA", "ABCDEFGH12345678");
    let encoded = base64::engine::general_purpose::STANDARD.encode(format!("the key is {key} ok"));
    let text = format!("payload: {encoded}");

    let on = scan_with(
        &text,
        ScanOptions {
            decode_base64: true,
        },
    );
    assert_eq!(on.len(), 1, "{on:?}");
    assert_eq!(on[0].kind, SecretKind::AwsAccessKey);
    assert_eq!(&text[on[0].range.clone()], encoded);
    assert!(!mask(&text, &on).contains(&encoded));

    let off = scan_with(
        &text,
        ScanOptions {
            decode_base64: false,
        },
    );
    assert!(
        !off.iter().any(|f| f.kind == SecretKind::AwsAccessKey),
        "{off:?}"
    );
    assert_eq!(scan(&text), on, "decoding is on by default");

    let plain = base64::engine::general_purpose::STANDARD
        .encode("nothing sensitive in this sentence at all");
    assert!(
        scan(&format!("data {plain}"))
            .iter()
            .all(|f| f.kind == SecretKind::HighEntropyBase64),
        "decoded prose carries no vendor secret"
    );
}

#[test]
fn private_key_without_footer_still_masks_the_base64_body() {
    let body = "MIIBOgIBAAJBAKj34GkxFhD90vcNLYLInFEX6Ppy1tPf9Cnzj4p4WGeKLs1Pt8Qu";
    let text = format!("key:\n-----BEGIN PRIVATE KEY-----\n{body}\n{body}\n thanks");
    let masked = mask(&text, &scan(&text));
    assert!(!masked.contains(body), "{masked}");
    assert!(masked.ends_with(" thanks"), "{masked}");
}

#[test]
fn two_private_keys_are_two_findings() {
    let block = "-----BEGIN PRIVATE KEY-----\nMIIBOgIBAAJBAKj34GkxFhD90vcNLYLInFEX6Ppy\n-----END PRIVATE KEY-----";
    let text = format!("{block}\nbetween\n{block}");
    let found: Vec<_> = scan(&text)
        .into_iter()
        .filter(|f| f.kind == SecretKind::PrivateKey)
        .collect();
    assert_eq!(found.len(), 2);
    assert_eq!(
        mask(&text, &found),
        format!("{REDACTED}\nbetween\n{REDACTED}")
    );
}

#[test]
fn pii_credit_card_requires_luhn() {
    let text = "card 4111 1111 1111 1111 and 4111-1111-1111-1111 but not 4111 1111 1111 1112";
    let found = pii::scan(text, &[PiiEntity::CreditCard]);
    assert_eq!(found.len(), 2, "{found:?}");
    assert!(found.iter().all(|f| f.kind == PiiEntity::CreditCard));
    assert_eq!(&text[found[0].range.clone()], "4111 1111 1111 1111");
    assert!(pii::scan("4111 1111 111", &[PiiEntity::CreditCard]).is_empty());
}

#[test]
fn pii_entities_are_selected_by_the_caller() {
    let text = "mail john.doe+x@example.co.uk from 192.168.1.10";
    let only_email = pii::scan(text, &[PiiEntity::Email]);
    assert_eq!(only_email.len(), 1);
    assert_eq!(
        &text[only_email[0].range.clone()],
        "john.doe+x@example.co.uk"
    );
    assert_eq!(pii::scan(text, &PiiEntity::ALL).len(), 2);
    assert!(pii::scan(text, &[]).is_empty());
}

#[test]
fn pii_identifiers_are_checked_not_just_shaped() {
    let cases: [(&str, PiiEntity, bool); 14] = [
        ("123-45-6789", PiiEntity::UsSsn, true),
        ("000-12-3456", PiiEntity::UsSsn, false),
        ("666-12-3456", PiiEntity::UsSsn, false),
        ("923-12-3456", PiiEntity::UsSsn, false),
        ("11010519491231002X", PiiEntity::CnIdCard, true),
        ("110105194912310021", PiiEntity::CnIdCard, false),
        ("192.168.1.10", PiiEntity::IpAddress, true),
        ("999.1.1.1", PiiEntity::IpAddress, false),
        ("2001:db8::8a2e:370:7334", PiiEntity::IpAddress, true),
        ("std::vector and 12:30:45", PiiEntity::IpAddress, false),
        ("+14155552671", PiiEntity::Phone, true),
        ("(415) 555-2671", PiiEntity::Phone, true),
        ("13800138000", PiiEntity::Phone, true),
        ("order 2026-11-06", PiiEntity::Phone, false),
    ];
    for (text, entity, expected) in cases {
        assert_eq!(
            !pii::scan(text, &[entity]).is_empty(),
            expected,
            "{entity:?} on {text:?}"
        );
    }
}

#[test]
fn pii_scan_sees_through_fullwidth_digits_and_zero_width_characters() {
    let text = "ssn 1\u{200B}23-45-67\u{FF18}9 end";
    let found = pii::scan(text, &[PiiEntity::UsSsn]);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(&text[found[0].range.clone()], "1\u{200B}23-45-67\u{FF18}9");
}

type InputMaker = fn(usize) -> String;
type ScanFn<'a> = &'a dyn Fn(&str);

const BASE_BYTES: usize = 512 * 1024;
const GROWTH_ALLOWANCE: u32 = 3;
const TIMER_FLOOR: Duration = Duration::from_millis(20);
const RUNS: usize = 3;

fn best_of(f: &dyn Fn(&str), input: &str) -> Duration {
    (0..RUNS)
        .map(|_| {
            let start = Instant::now();
            f(input);
            start.elapsed()
        })
        .min()
        .unwrap_or_default()
}

fn assert_linear(name: &str, make: fn(usize) -> String, f: &dyn Fn(&str)) {
    let small = make(BASE_BYTES);
    let large = make(2 * BASE_BYTES);
    let t1 = best_of(f, &small).max(TIMER_FLOOR);
    let t2 = best_of(f, &large);
    assert!(
        t2 <= t1 * GROWTH_ALLOWANCE,
        "{name}: {t1:?} for {BASE_BYTES} bytes but {t2:?} for twice the input"
    );
}

#[test]
fn scan_time_grows_linearly_with_adversarial_input() {
    let words = matcher(
        &["needle".to_owned(), "hay".to_owned()],
        MatchMode::WholeWord,
    )
    .unwrap();
    let inputs: [(&str, InputMaker); 7] = [
        ("plain run", |n| "a".repeat(n)),
        ("key headers without footer", |n| {
            "-----BEGIN PRIVATE KEY-----\n".repeat(n / 28)
        }),
        ("emails", |n| "a@".repeat(n / 2)),
        ("ipv4 chain", |n| "1.1.1.".repeat(n / 6)),
        ("keyword chain", |n| "password=".repeat(n / 9)),
        ("non-ascii", |n| "A".repeat(n - 1) + "\u{200B}"),
        ("digit groups", |n| "1 ".repeat(n / 2)),
    ];
    let functions: [(&str, ScanFn); 4] = [
        ("secrets", &|s| {
            scan(s);
        }),
        ("pii", &|s| {
            pii::scan(s, &PiiEntity::ALL);
        }),
        ("code", &|s| {
            fenced_blocks(s);
        }),
        ("words", &|s| {
            words.is_match(s);
        }),
    ];
    for (input, make) in inputs {
        for (function, f) in functions {
            assert_linear(&format!("{function} on {input}"), make, f);
        }
    }
}

#[test]
fn fenced_code_languages_and_confidence() {
    let text =
        "intro\n```python\nprint('x')\n```\nmiddle\n~~~~\nsudo rm -rf /tmp/x\necho done\n~~~~\nend";
    let blocks = fenced_blocks(text);
    assert_eq!(blocks.len(), 2);
    assert_eq!(blocks[0].lang.as_deref(), Some("python"));
    assert_eq!(blocks[0].confidence, 1.0);
    assert!(text[blocks[0].range.clone()].starts_with("```python"));
    assert!(text[blocks[0].range.clone()].ends_with("```\n"));
    assert_eq!(blocks[1].lang.as_deref(), Some("bash"));
    assert!(blocks[1].confidence > 0.0 && blocks[1].confidence < 1.0);

    let prose = fenced_blocks("```\njust some words here\n```");
    assert_eq!(prose[0].lang, None);
    assert_eq!(prose[0].confidence, 0.0);
}

#[test]
fn fenced_blocks_survive_a_missing_closing_fence_and_obfuscation() {
    let open = "```js\nconsole.log(1)\nrest of the message";
    let blocks = fenced_blocks(open);
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0].lang.as_deref(), Some("javascript"));
    assert_eq!(blocks[0].range.end, open.len());

    let zero_width = "``\u{200B}`python\nprint(1)\n```";
    assert!(contains_language(zero_width, &["python"], 1.0));

    let fullwidth_fence = "\u{FF40}\u{FF40}\u{FF40}python\nprint(1)\n\u{FF40}\u{FF40}\u{FF40}";
    assert!(contains_language(fullwidth_fence, &["python"], 1.0));

    assert!(fenced_blocks("inline ```not a fence``` here").is_empty());
}

#[test]
fn contains_language_honours_aliases_and_the_confidence_floor() {
    let tagged = "```py\nx = 1\n```";
    assert!(contains_language(tagged, &["Python"], 0.99));
    assert!(contains_language(tagged, &["ruby", "python3"], 0.5));
    assert!(!contains_language(tagged, &["bash"], 0.0));

    let untagged = "```\ndef f(self):\n    print(1)\n```";
    assert!(contains_language(untagged, &["python"], 0.5));
    assert!(!contains_language(untagged, &["python"], 1.0));
    assert_eq!(canonical_language("{.Shell}"), "bash");
    assert_eq!(canonical_language("Rust"), "rust");
}

#[test]
fn banned_words_substring_is_case_insensitive() {
    let words = ["Bad Word".to_owned(), "spam".to_owned(), String::new()];
    let m = matcher(&words, MatchMode::SubstringCaseInsensitive).unwrap();
    let text = "This is a BAD WORD, and Spammers love it. sp\u{200B}am too";
    let found = m.find_all(text);
    assert_eq!(found.iter().map(|f| f.word).collect::<Vec<_>>(), [0, 1, 1]);
    assert_eq!(&text[found[0].range.clone()], "BAD WORD");
    assert_eq!(&text[found[1].range.clone()], "Spam");
    assert_eq!(&text[found[2].range.clone()], "sp\u{200B}am");
    assert!(m.is_match("xxSPAMxx"));
    assert!(!m.is_match("nothing to see"));
    assert!(
        !matcher(&[String::new()], MatchMode::SubstringCaseInsensitive)
            .unwrap()
            .is_match("anything")
    );
}

#[test]
fn whole_word_mode_respects_word_boundaries() {
    let words = ["spam".to_owned(), "\u{8FDD}\u{7981}".to_owned()];
    let m = matcher(&words, MatchMode::WholeWord).unwrap();
    assert!(m.is_match("Spam!"));
    assert!(m.is_match("a spam, b"));
    assert!(!m.is_match("spammer"));
    assert!(!m.is_match("antispam"));
    assert!(!m.is_match("spam_bot"));
    assert!(!m.is_match("spam2"));
    assert!(m.is_match("\u{8FD9}\u{662F}\u{8FDD}\u{7981}\u{5185}\u{5BB9}"));
    assert_eq!(m.find_all("spam and spammer and SPAM").len(), 2);
}

#[test]
fn unicode_case_folding_matches_non_ascii_words() {
    let m = matcher(
        &["\u{00C9}cole".to_owned()],
        MatchMode::SubstringCaseInsensitive,
    )
    .unwrap();
    assert!(m.is_match("la \u{00E9}COLE est ferm\u{00E9}e"));
}

#[test]
fn a_false_info_string_cannot_hide_code() {
    let disguised = "```text\nsudo rm -rf /tmp/x\necho hi\n```";
    let blocks = fenced_blocks(disguised);
    assert_eq!(blocks[0].lang.as_deref(), Some("text"));
    assert_eq!(
        blocks[0].detected.first().map(|d| d.0.as_str()),
        Some("bash")
    );
    assert!(contains_language(disguised, &["bash"], 0.5));
    assert!(contains_language(disguised, &["text"], 1.0));
    assert!(!contains_language(disguised, &["bash"], 0.99));

    let wrong_language = "```python\nsudo rm -rf /tmp/x\necho hi\n```";
    assert!(contains_language(wrong_language, &["bash"], 0.5));

    let prose = "```python\njust some words here\n```";
    assert!(!contains_language(prose, &["bash"], 0.0));
}

#[test]
fn card_number_after_luhn_noise_is_still_found() {
    let card = "4111 1111 1111 1111";
    for text in [
        format!("ref 9999 {card} end"),
        format!("ref {card} 1234 5 end"),
        format!("ref 1234 5678 {card} 8765 end"),
    ] {
        let found = pii::scan(&text, &[PiiEntity::CreditCard]);
        assert!(
            found.iter().any(|f| &text[f.range.clone()] == card),
            "card not found as its own range in {text:?}: {found:?}"
        );
        let masked = mask(&text, &found);
        assert!(!masked.contains(card), "{masked}");
        assert!(masked.starts_with("ref "), "{masked}");
        assert!(masked.ends_with(" end"), "{masked}");
    }
}

#[test]
fn format_and_filler_characters_cannot_split_a_secret() {
    let tail = "ABCDEFGH12345678";
    for filler in [
        '\u{3164}',
        '\u{115F}',
        '\u{1160}',
        '\u{FFA0}',
        '\u{17B4}',
        '\u{17B5}',
        '\u{061C}',
        '\u{206A}',
        '\u{2064}',
        '\u{E0041}',
        '\u{E0000}',
        '\u{00AD}',
        '\u{FFFB}',
    ] {
        let variant = format!("AK{filler}IA{tail}");
        let text = format!("é {variant} é");
        let findings = scan(&text);
        assert_eq!(findings.len(), 1, "U+{:04X}: {findings:?}", filler as u32);
        assert_eq!(&text[findings[0].range.clone()], variant);
    }
}

#[test]
fn partially_overlapping_findings_are_both_masked() {
    let noise = "qZ8xLm3Vb7Nc2PdR9kYtW5uHj1GfS6aEoX4iBnKe";
    let body = "MIIBOgIBAAJBAKj34GkxFhD90vcNLYLInFEX6Ppy1tPf9Cnzj4p4WGeKLs1Pt8Qu";
    let text =
        format!("{noise}-----BEGIN PRIVATE KEY-----\n{body}\n{body}\n-----END PRIVATE KEY-----");
    let findings = scan(&text);
    assert!(
        findings.len() >= 2,
        "the noise span and the key block overlap partially: {findings:?}"
    );
    let masked = mask(&text, &findings);
    assert!(!masked.contains(body), "{masked}");
    assert!(!masked.contains("PRIVATE KEY"), "{masked}");
    assert_eq!(masked, REDACTED);
}

#[test]
fn tokens_of_another_language_cannot_steal_the_classification() {
    let stuffed = "```\nsudo rm -rf /tmp/x\ndef elif print( import self.\n```";
    let blocks = fenced_blocks(stuffed);
    assert_eq!(
        blocks[0].detected.first().map(|d| d.0.as_str()),
        Some("python"),
        "the stuffed language wins the top spot"
    );
    assert!(contains_language(stuffed, &["bash"], 0.5));
    assert!(contains_language(stuffed, &["python"], 0.8));
    assert!(!contains_language(stuffed, &["rust"], 0.0));

    let tagged = "```text\nsudo rm -rf /tmp/x\ndef elif print( import self.\n```";
    assert!(contains_language(tagged, &["bash"], 0.5));
}

#[test]
fn variation_selectors_and_joiners_cannot_split_a_secret() {
    let tail = "ABCDEFGH12345678";
    for filler in ['\u{FE00}', '\u{FE0F}', '\u{034F}', '\u{E0100}', '\u{E01EF}'] {
        let variant = format!("AK{filler}IA{tail}");
        let text = format!("é {variant} é");
        let findings = scan(&text);
        assert_eq!(findings.len(), 1, "U+{:04X}: {findings:?}", filler as u32);
        assert_eq!(&text[findings[0].range.clone()], variant);
    }
}
