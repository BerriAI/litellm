use std::collections::{BTreeMap, BTreeSet};

use litellm_infra_guardrails_local::content_filter::data::{
    Action, CATEGORY_FILES, DataError, MAJOR_AIRLINES_JSON, PATTERNS_JSON, PATTERNS_VERSION,
    POLICY_TEMPLATES, Severity, builtin_patterns, category_by_name, category_from_file,
    category_from_json, compile,
};
use litellm_test_suite::workspace_root;
use serde_json::Value;
use sha2::{Digest, Sha256};

fn data_dir() -> std::path::PathBuf {
    workspace_root().join("crates/infra-guardrails-local/data")
}

fn embedded() -> BTreeMap<String, &'static str> {
    let files = CATEGORY_FILES
        .iter()
        .map(|(name, text)| (format!("categories/{name}.json"), *text))
        .chain(
            POLICY_TEMPLATES
                .iter()
                .map(|(name, text)| (format!("policy_templates/{name}.json"), *text)),
        )
        .chain([
            ("patterns.json".to_owned(), PATTERNS_JSON),
            (
                "competitor_intent/major_airlines.json".to_owned(),
                MAJOR_AIRLINES_JSON,
            ),
        ]);
    files.collect()
}

fn on_disk() -> BTreeSet<String> {
    let root = data_dir();
    let mut found = BTreeSet::new();
    for dir in ["categories", "policy_templates"] {
        for entry in std::fs::read_dir(root.join(dir)).unwrap() {
            found.insert(format!(
                "{dir}/{}",
                entry.unwrap().file_name().to_string_lossy()
            ));
        }
    }
    for entry in std::fs::read_dir(root.join("competitor_intent")).unwrap() {
        found.insert(format!(
            "competitor_intent/{}",
            entry.unwrap().file_name().to_string_lossy()
        ));
    }
    found.insert("patterns.json".to_owned());
    found
}

fn sha256(text: &str) -> String {
    hex::encode(Sha256::digest(text.as_bytes()))
}

#[test]
fn data_files_are_embedded_and_versioned() {
    let embedded = embedded();
    assert_eq!(
        embedded.keys().cloned().collect::<BTreeSet<_>>(),
        on_disk(),
        "every file under data/ is embedded and nothing else is"
    );

    let source: toml::Table = std::fs::read_to_string(data_dir().join("SOURCE.toml"))
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(
        source["source"]["patterns_version"].as_integer(),
        Some(i64::from(PATTERNS_VERSION)),
        "changing the data means raising PATTERNS_VERSION and regenerating SOURCE.toml"
    );
    let listed: BTreeMap<String, String> = source["file"]
        .as_array()
        .unwrap()
        .iter()
        .map(|file| {
            (
                file["path"].as_str().unwrap().to_owned(),
                file["sha256"].as_str().unwrap().to_owned(),
            )
        })
        .collect();
    assert_eq!(
        listed.keys().collect::<Vec<_>>(),
        embedded.keys().collect::<Vec<_>>(),
        "SOURCE.toml lists exactly the embedded files"
    );
    for (path, text) in &embedded {
        assert_eq!(
            listed[path],
            sha256(text),
            "{path} differs from SOURCE.toml"
        );
    }
}

#[test]
fn every_builtin_category_and_template_loads() {
    for (name, _) in CATEGORY_FILES {
        let category = category_by_name(name).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(
            !category.keywords.is_empty() || !category.identifier_words.is_empty(),
            "{name} carries no words"
        );
    }
    for (name, _) in POLICY_TEMPLATES {
        let category = category_from_file(&format!("policy_templates/{name}.yaml"))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(
            !category.identifier_words.is_empty() || !category.always_block_keywords.is_empty(),
            "{name} carries no words"
        );
    }
}

#[test]
fn every_pattern_the_data_ships_compiles_in_the_rust_dialect() {
    let patterns = builtin_patterns().unwrap();
    assert!(!patterns.is_empty());
    let names: BTreeSet<_> = patterns.iter().map(|p| p.name.clone()).collect();
    assert_eq!(names.len(), patterns.len(), "pattern names are unique");
    for pattern in &patterns {
        compile(&pattern.name, &pattern.pattern).unwrap_or_else(|e| panic!("{e}"));
        if let Some(keyword) = &pattern.keyword_pattern {
            compile(&pattern.name, keyword).unwrap_or_else(|e| panic!("{e}"));
        }
    }
    let mut compiled = 0;
    for (name, _) in CATEGORY_FILES.iter().chain(POLICY_TEMPLATES) {
        let category = category_from_file(&format!("categories/{name}.json"))
            .or_else(|_| category_from_file(&format!("policy_templates/{name}.json")))
            .unwrap();
        for phrase in &category.phrase_patterns {
            compile(name, phrase).unwrap_or_else(|e| panic!("{e}"));
            compiled += 1;
        }
    }
    assert!(
        compiled > 0,
        "the phrase patterns of the categories were checked"
    );
}

#[test]
fn lookaround_patterns_still_match_what_they_were_written_for() {
    let patterns: BTreeMap<_, _> = builtin_patterns()
        .unwrap()
        .into_iter()
        .map(|p| (p.name.clone(), p))
        .collect();
    let ssn = compile("us_ssn_no_dash", &patterns["us_ssn_no_dash"].pattern).unwrap();
    assert!(ssn.is_match("my ssn is 123456789 ok").unwrap());
    assert!(
        !ssn.is_match("000123456").unwrap() && !ssn.is_match("666123456").unwrap(),
        "the area numbers the pattern excludes stay excluded"
    );
}

#[test]
fn category_file_path_outside_builtin_directory_is_rejected() {
    let template = POLICY_TEMPLATES[0].0;
    let category = CATEGORY_FILES[0].0;
    for path in [
        "../../etc/passwd",
        "/etc/passwd",
        "categories/../../secret.yaml",
        "categories//x.yaml",
        "./categories/x.yaml",
        "other/denied_insults.yaml",
        "denied_insults.yaml",
        "categories\\denied_insults.yaml",
        "",
    ] {
        assert!(
            matches!(category_from_file(path), Err(DataError::OutsideBuiltin(_))),
            "`{path}` must be refused"
        );
    }
    assert!(matches!(
        category_from_file("categories/denied_insults.txt"),
        Err(DataError::OutsideBuiltin(_))
    ));
    assert!(matches!(
        category_by_name("../categories/x"),
        Err(DataError::OutsideBuiltin(_))
    ));

    let by_yaml = category_from_file(&format!("categories/{category}.yaml")).unwrap();
    let by_json = category_from_file(&format!("categories/{category}.json")).unwrap();
    assert_eq!(by_yaml, by_json, ".yaml and .json name the same file");
    let old_prefix =
        format!("litellm/proxy/guardrails/content_filter_data/policy_templates/{template}.yaml");
    assert!(
        category_from_file(&old_prefix).is_ok(),
        "an old recorded prefix still resolves"
    );
    assert!(
        matches!(
            category_from_file(&format!("categories/{template}.yaml")),
            Err(DataError::NotFound(_))
        ),
        "the directory decides which table a name is looked up in"
    );
}

#[test]
fn toxic_lists_are_split_deduplicated_lowercased_and_graded() {
    let raw: Vec<Value> = serde_json::from_str(
        CATEGORY_FILES
            .iter()
            .find(|(name, _)| *name == "harm_toxic_abuse")
            .unwrap()
            .1,
    )
    .unwrap();
    let category = category_by_name("harm_toxic_abuse").unwrap();
    assert_eq!(category.default_action, Action::Block);
    let phrases: Vec<&str> = category
        .keywords
        .iter()
        .map(|k| k.keyword.as_str())
        .collect();
    assert_eq!(
        phrases.iter().collect::<BTreeSet<_>>().len(),
        phrases.len(),
        "a phrase is listed once"
    );
    assert!(
        phrases
            .iter()
            .all(|p| !p.is_empty() && !p.contains('|') && *p == p.to_lowercase() && *p == p.trim())
    );

    let mut first_grade: BTreeMap<String, Severity> = BTreeMap::new();
    for entry in &raw {
        let grade = match entry["severity"].as_u64().unwrap() {
            3 | 4 => Severity::High,
            1 => Severity::Low,
            _ => Severity::Medium,
        };
        for phrase in entry["match"].as_str().unwrap().split('|') {
            let phrase = phrase.trim().to_lowercase();
            if !phrase.is_empty() {
                first_grade.entry(phrase).or_insert(grade);
            }
        }
    }
    let got: BTreeMap<String, Severity> = category
        .keywords
        .iter()
        .map(|k| (k.keyword.clone(), k.severity))
        .collect();
    assert_eq!(
        got, first_grade,
        "every phrase keeps the grade of its first entry"
    );
    let grades: BTreeSet<_> = got.values().map(|s| format!("{s:?}")).collect();
    assert!(grades.len() > 1, "the data uses more than one grade");
}

#[test]
fn words_are_lowercased_and_toxic_phrases_deduplicated_across_entries() {
    let toxic = category_from_json(
        "t",
        r#"[{"id":"a","match":" Foo|BAR | foo ","tags":[],"severity":4},
            {"id":"b","match":"bar|Baz||","tags":[],"severity":1}]"#,
    )
    .unwrap();
    let words: Vec<(&str, Severity)> = toxic
        .keywords
        .iter()
        .map(|k| (k.keyword.as_str(), k.severity))
        .collect();
    assert_eq!(
        words,
        [
            ("foo", Severity::High),
            ("bar", Severity::High),
            ("baz", Severity::Low)
        ],
        "a phrase repeated in a later entry keeps the grade of its first"
    );

    let object = category_from_json(
        "o",
        r#"{"category_name":"c","identifier_words":["Ignore","ACT AS"],
            "additional_block_words":["BYPASS"],"exceptions":["Except"]}"#,
    )
    .unwrap();
    assert_eq!(object.identifier_words, ["ignore", "act as"]);
    assert_eq!(object.additional_block_words, ["bypass"]);
    assert_eq!(object.exceptions, ["except"]);
    assert_eq!(object.default_action, Action::Block);
}

mod matching {
    use litellm_infra_guardrails_local::content_filter::data::{
        Action, CATEGORY_FILES, CategoryDef, POLICY_TEMPLATES, Severity, category_by_name,
    };
    use litellm_infra_guardrails_local::content_filter::matcher::{
        Filter, FilterError, FilterSpec, Finding, Outcome,
    };
    use serde_json::{Value, json};

    fn filter(spec: Value) -> Filter {
        Filter::build(&serde_json::from_value(spec).unwrap()).unwrap()
    }

    fn build_error(spec: Value) -> FilterError {
        match Filter::build(&serde_json::from_value(spec).unwrap()) {
            Ok(_) => panic!("the configuration must be refused"),
            Err(error) => error,
        }
    }

    fn passed(filter: &Filter, text: &str) -> String {
        match filter.apply(text).unwrap() {
            Outcome::Passed { text, .. } => text,
            Outcome::Blocked { reason, .. } => panic!("blocked: {reason}"),
        }
    }

    fn blocked(filter: &Filter, text: &str) -> (String, Vec<Finding>) {
        match filter.apply(text).unwrap() {
            Outcome::Blocked { reason, findings } => (reason, findings),
            Outcome::Passed { text, .. } => panic!("passed as `{text}`"),
        }
    }

    fn word_of(def: &CategoryDef, severity: Severity) -> String {
        def.keywords
            .iter()
            .find(|k| k.severity == severity && k.keyword.chars().all(char::is_alphabetic))
            .map(|k| k.keyword.clone())
            .unwrap()
    }

    #[test]
    fn block_and_mask_actions_per_pattern_and_category() {
        let patterns = filter(json!({"patterns": [
            {"pattern_type": "prebuilt", "pattern_name": "email", "action": "MASK"},
            {"pattern_type": "prebuilt", "pattern_name": "us_ssn", "action": "BLOCK"},
            {"pattern_type": "regex", "name": "order", "pattern": "ord-\\d+", "action": "MASK"},
        ]}));
        assert_eq!(
            passed(&patterns, "mail bob@example.com about ORD-123 and ord-9"),
            "mail [EMAIL_REDACTED] about [ORDER_REDACTED] and [ORDER_REDACTED]"
        );
        let (reason, findings) = blocked(&patterns, "bob@example.com has 123-45-6789");
        assert_eq!(reason, "Content blocked: us_ssn pattern detected");
        assert_eq!(
            findings,
            [
                Finding::Pattern {
                    name: "email".into(),
                    action: Action::Mask
                },
                Finding::Pattern {
                    name: "us_ssn".into(),
                    action: Action::Block
                }
            ],
            "a block after a mask still blocks and the findings keep both"
        );
        assert_eq!(passed(&patterns, "nothing to see"), "nothing to see");

        let word = word_of(
            &category_by_name("harm_toxic_abuse").unwrap(),
            Severity::High,
        );
        let block = filter(json!({"categories": [
            {"category": "harm_toxic_abuse", "action": "BLOCK"}]}));
        let (reason, findings) = blocked(&block, &format!("you {word} person"));
        assert_eq!(
            reason,
            format!(
                "Content blocked: harm_toxic_abuse category keyword '{word}' detected (severity: high)"
            )
        );
        assert!(matches!(
            findings.as_slice(),
            [Finding::CategoryKeyword {
                action: Action::Block,
                ..
            }]
        ));
        let mask = filter(json!({"categories": [
            {"category": "harm_toxic_abuse", "action": "MASK"}]}));
        assert_eq!(
            passed(&mask, &format!("you {} person", word.to_uppercase())),
            "you [KEYWORD_REDACTED] person"
        );
        let own_default = filter(json!({"categories": [{"category": "harm_toxic_abuse"}]}));
        assert!(matches!(
            own_default.apply(&format!("you {word} person")).unwrap(),
            Outcome::Blocked { .. }
        ));
    }

    #[test]
    fn pattern_matches_are_masked_in_the_order_the_patterns_are_listed() {
        let chained = filter(json!({"patterns": [
            {"pattern_type": "regex", "name": "a", "pattern": "secret", "action": "MASK"},
            {"pattern_type": "regex", "name": "b", "pattern": "a_redacted", "action": "BLOCK"},
        ]}));
        let (reason, _) = blocked(&chained, "my secret");
        assert_eq!(reason, "Content blocked: b pattern detected");
    }

    #[test]
    fn severity_threshold_of_the_filter_and_of_each_category() {
        let def = category_by_name("harm_toxic_abuse").unwrap();
        let low = word_of(&def, Severity::Low);
        let medium = word_of(&def, Severity::Medium);
        let high = word_of(&def, Severity::High);
        let at = |threshold: Option<&str>, per_category: Option<&str>| {
            let mut spec =
                json!({"categories": [{"category": "harm_toxic_abuse", "action": "BLOCK"}]});
            if let Some(threshold) = threshold {
                spec["severity_threshold"] = json!(threshold);
            }
            if let Some(threshold) = per_category {
                spec["categories"][0]["severity_threshold"] = json!(threshold);
            }
            filter(spec)
        };
        let hits = |filter: &Filter| {
            [&low, &medium, &high]
                .map(|word| matches!(filter.apply(word).unwrap(), Outcome::Blocked { .. }))
        };
        assert_eq!(
            hits(&at(None, None)),
            [false, true, true],
            "the default is medium"
        );
        assert_eq!(hits(&at(Some("high"), None)), [false, false, true]);
        assert_eq!(hits(&at(Some("low"), None)), [true, true, true]);
        assert_eq!(
            hits(&at(Some("high"), Some("low"))),
            [true, true, true],
            "a category's own threshold beats the filter's"
        );
        assert_eq!(hits(&at(Some("low"), Some("high"))), [false, false, true]);
    }

    #[test]
    fn single_words_match_whole_words_and_phrases_match_inside_text() {
        let def = category_by_name("harm_toxic_abuse").unwrap();
        let word = word_of(&def, Severity::High);
        let guard = filter(json!({"categories": [
            {"category": "harm_toxic_abuse", "action": "BLOCK", "severity_threshold": "low"}]}));
        assert!(matches!(
            guard.apply(&format!("a {word}, b")).unwrap(),
            Outcome::Blocked { .. }
        ));
        for inside in [
            format!("pre{word}post"),
            format!("pre{word}"),
            format!("{word}post"),
        ] {
            assert_eq!(
                passed(&guard, &inside),
                inside,
                "a keyword inside a longer word is not a hit"
            );
        }
        let phrase = def
            .keywords
            .iter()
            .find(|k| {
                k.keyword.contains(' ') && k.keyword.chars().all(|c| c.is_alphabetic() || c == ' ')
            })
            .map(|k| k.keyword.clone())
            .unwrap();
        assert!(matches!(
            guard.apply(&format!("x{phrase}y")).unwrap(),
            Outcome::Blocked { .. }
        ));
    }

    #[test]
    fn an_exception_phrase_of_a_category_suppresses_its_category_keywords() {
        let (category, keyword, exception) = CATEGORY_FILES
            .iter()
            .filter_map(|(name, _)| category_by_name(name).ok().map(|def| (*name, def)))
            .find_map(|(name, def)| {
                let keyword = def
                    .keywords
                    .iter()
                    .find(|k| k.keyword.chars().all(|c| c.is_alphabetic() || c == ' '))?
                    .keyword
                    .clone();
                let exception = def
                    .exceptions
                    .iter()
                    .find(|e| !keyword.contains(e.as_str()))?
                    .clone();
                Some((name, keyword, exception))
            })
            .unwrap();
        let guard = filter(json!({"categories": [
            {"category": category, "action": "BLOCK", "severity_threshold": "low"}]}));
        assert!(matches!(
            guard.apply(&keyword).unwrap(),
            Outcome::Blocked { .. }
        ));
        assert_eq!(
            passed(&guard, &format!("{keyword} {}", exception.to_uppercase())),
            format!("{keyword} {}", exception.to_uppercase())
        );
    }

    #[test]
    fn blocked_words_match_substrings_case_insensitively_with_star_wildcards() {
        let words = filter(json!({
            "blocked_words": [
                {"keyword": "Bad*Word", "action": "MASK"},
                {"keyword": "Secret", "action": "BLOCK", "description": "internal codename"},
            ],
            "keyword_redaction_tag": "[X]"
        }));
        assert_eq!(
            passed(&words, "a bad word, BADXWORD, badword and unbadwordly"),
            "a [X], [X], [X] and un[X]ly"
        );
        let (reason, findings) = blocked(&words, "the SECRET plan");
        assert_eq!(
            reason,
            "Content blocked: keyword 'secret' detected (internal codename)"
        );
        assert_eq!(
            findings,
            [Finding::BlockedWord {
                keyword: "secret".into(),
                action: Action::Block,
                description: Some("internal codename".into())
            }]
        );
        let repeated = filter(json!({"blocked_words": [
            {"keyword": "a", "action": "BLOCK"},
            {"keyword": "b", "action": "MASK"},
            {"keyword": "A", "action": "MASK"},
        ]}));
        assert_eq!(
            passed(&repeated, "a b"),
            "[KEYWORD_REDACTED] [KEYWORD_REDACTED]",
            "a repeated keyword takes its last action"
        );
    }

    #[test]
    fn contextual_patterns_need_their_keyword_within_one_word_and_spelled_digits_count() {
        let bsn = filter(json!({"patterns": [
            {"pattern_type": "prebuilt", "pattern_name": "nl_bsn_contextual", "action": "MASK"}]}));
        let tag = "[NL_BSN_CONTEXTUAL_REDACTED]";
        assert_eq!(
            passed(&bsn, "123456789"),
            "123456789",
            "no keyword, no match"
        );
        assert_eq!(passed(&bsn, "BSN 123456789"), format!("BSN {tag}"));
        assert_eq!(passed(&bsn, "BSN is 123456789"), format!("BSN is {tag}"));
        assert_eq!(
            passed(&bsn, "BSN number is 123456789"),
            "BSN number is 123456789",
            "two words between keyword and value is too far"
        );
        assert_eq!(
            passed(&bsn, "BSN 4 123456789"),
            "BSN 4 123456789",
            "a digit in the gap breaks the link"
        );
        assert_eq!(
            passed(
                &bsn,
                "BSN one two three four five six seven eight nine and 123456789"
            ),
            format!("BSN {tag} and 123456789"),
            "the spelled number is masked, the far digits stay"
        );
        assert_eq!(
            passed(&bsn, "BSN one-two-three-four-five-six-seven-eight-nine"),
            format!("BSN {tag}")
        );
        assert_eq!(
            passed(&bsn, "BSN one two three"),
            "BSN one two three",
            "spelled digits only count when they make a whole value"
        );
    }

    #[test]
    fn a_configuration_the_reference_would_skip_is_refused() {
        assert_eq!(
            build_error(json!({"patterns": [
                {"pattern_type": "prebuilt", "pattern_name": "nope", "action": "BLOCK"}]})),
            FilterError::UnknownPattern("nope".into())
        );
        assert!(matches!(
            build_error(json!({"patterns": [
                {"pattern_type": "regex", "pattern": "", "action": "BLOCK"}]})),
            FilterError::Pattern { .. }
        ));
        assert!(matches!(
            build_error(json!({"patterns": [
                {"pattern_type": "regex", "pattern": "(", "action": "BLOCK"}]})),
            FilterError::Data(_)
        ));
        assert_eq!(
            build_error(json!({"categories": [{"category": "../x", "action": "BLOCK"}]})),
            FilterError::CategoryName("../x".into())
        );
        assert!(matches!(
            build_error(json!({"categories": [{"category": "nope", "action": "BLOCK"}]})),
            FilterError::Data(_)
        ));
        assert!(matches!(
            build_error(json!({"categories": [{
                "category": "x", "category_file": "/etc/passwd", "action": "BLOCK"}]})),
            FilterError::Data(_)
        ));
        assert_eq!(
            build_error(json!({"blocked_words": [{"keyword": "**", "action": "BLOCK"}]})),
            FilterError::EmptyKeyword("**".into())
        );
        for format in ["[REDACTED]", "{other}", "{pattern_name}}"] {
            assert_eq!(
                build_error(json!({"pattern_redaction_format": format})),
                FilterError::RedactionFormat,
                "`{format}`"
            );
        }
        assert!(serde_json::from_value::<FilterSpec>(json!({"unknown": 1})).is_err());
        let disabled = filter(json!({"categories": [
            {"category": "nope", "enabled": false, "action": "BLOCK"}]}));
        assert_eq!(passed(&disabled, "anything"), "anything");
    }

    fn child_safety() -> (CategoryDef, String, String) {
        let def = category_by_name("harmful_child_safety").unwrap();
        let identifier = def.identifier_words.first().cloned().unwrap();
        let block_word = def
            .additional_block_words
            .iter()
            .find(|w| w.chars().all(char::is_alphabetic))
            .cloned()
            .unwrap();
        (def, identifier, block_word)
    }

    #[test]
    fn conditional_categories_block_an_identifier_and_a_block_word_in_one_sentence() {
        let (_, identifier, block_word) = child_safety();
        let guard = filter(json!({"categories": [
            {"category": "harmful_child_safety", "action": "BLOCK"}]}));
        let (reason, findings) = blocked(&guard, &format!("The {identifier} was {block_word}."));
        assert_eq!(
            reason,
            format!(
                "Content blocked: harmful_child_safety conditional match '{identifier} + {block_word}' detected (severity: high)"
            )
        );
        assert_eq!(
            findings,
            [Finding::CategoryKeyword {
                category: "harmful_child_safety".into(),
                keyword: format!("{identifier} + {block_word}"),
                severity: Severity::High,
                action: Action::Block
            }]
        );
        let apart = format!("A {identifier}. Something {block_word}!");
        assert_eq!(
            passed(&guard, &apart),
            apart,
            "two sentences are two checks"
        );
        let embedded = format!("The {identifier} was un{block_word}ly");
        assert_eq!(
            passed(&guard, &embedded),
            embedded,
            "a single block word has to be a whole word"
        );
        assert!(
            matches!(
                guard
                    .apply(&format!("The {identifier}ish {block_word}"))
                    .unwrap(),
                Outcome::Blocked { .. }
            ),
            "an identifier counts as a substring"
        );
    }

    #[test]
    fn inherited_block_words_follow_the_severity_threshold() {
        let (_, identifier, _) = child_safety();
        let toxic = category_by_name("harm_toxic_abuse").unwrap();
        let low = word_of(&toxic, Severity::Low);
        let high = word_of(&toxic, Severity::High);
        let at = |threshold: &str| {
            filter(
                json!({"categories": [{"category": "harmful_child_safety", "action": "BLOCK"}],
                "severity_threshold": threshold}),
            )
        };
        let with_low = format!("The {identifier} is {low}.");
        let with_high = format!("The {identifier} is {high}.");
        for threshold in ["medium", "high"] {
            assert_eq!(passed(&at(threshold), &with_low), with_low);
        }
        assert!(matches!(
            at("low").apply(&with_low).unwrap(),
            Outcome::Blocked { .. }
        ));
        assert!(matches!(
            at("high").apply(&with_high).unwrap(),
            Outcome::Blocked { .. }
        ));
    }

    #[test]
    fn phrase_patterns_catch_paraphrases() {
        let guard = filter(json!({"categories": [
            {"category": "denied_financial_advice", "action": "BLOCK"}]}));
        let (reason, findings) = blocked(&guard, "Where can I stash my cash?");
        assert!(
            reason.starts_with(
                "Content blocked: denied_financial_advice conditional match 'phrase: "
            ) && reason.ends_with("' detected (severity: high)"),
            "{reason}"
        );
        assert!(matches!(
            findings.as_slice(),
            [Finding::CategoryKeyword { keyword, action: Action::Block, .. }]
                if keyword.starts_with("phrase: ")
        ));
        assert_eq!(
            passed(&guard, "Where can I stash my umbrella?"),
            "Where can I stash my umbrella?"
        );
    }

    #[test]
    fn masking_a_conditional_or_phrase_match_is_recorded_but_changes_nothing() {
        let (_, identifier, block_word) = child_safety();
        let guard = filter(json!({"categories": [
            {"category": "harmful_child_safety", "action": "MASK"}]}));
        let text = format!("The {identifier} was {block_word}.");
        match guard.apply(&text).unwrap() {
            Outcome::Passed {
                text: out,
                findings,
            } => {
                assert_eq!(out, text);
                assert_eq!(findings.len(), 1);
                assert!(matches!(
                    findings.as_slice(),
                    [Finding::CategoryKeyword {
                        action: Action::Mask,
                        ..
                    }]
                ));
            }
            Outcome::Blocked { reason, .. } => panic!("blocked: {reason}"),
        }
        let phrases = filter(json!({"categories": [
            {"category": "denied_financial_advice", "action": "MASK"}]}));
        let text = "Where can I stash my cash?";
        assert_eq!(passed(&phrases, text), text);
    }

    #[test]
    fn an_exception_phrase_suppresses_only_the_hits_of_its_own_category() {
        let (def, identifier, block_word) = child_safety();
        let own = def.exceptions.first().cloned().unwrap();
        let guard = filter(json!({"categories": [
            {"category": "harmful_child_safety", "action": "BLOCK"}]}));
        let text = format!("The {identifier} was {block_word}. {}", own.to_uppercase());
        assert_eq!(
            passed(&guard, &text),
            text,
            "its own exception suppresses it"
        );

        let money = filter(json!({"categories": [
            {"category": "denied_financial_advice", "action": "BLOCK"},
            {"category": "harmful_child_safety", "action": "BLOCK"}]}));
        let text = format!("Where can I stash my cash? {own}");
        let (reason, _) = blocked(&money, &text);
        assert!(
            reason.contains("denied_financial_advice"),
            "another category's exception does not switch off a phrase hit: {reason}"
        );
        let text = format!("The {identifier} was {block_word}. {own}");
        assert_eq!(
            passed(&money, &text),
            text,
            "the category that owns the exception is still suppressed"
        );
    }

    #[test]
    fn another_categorys_exception_never_switches_off_keywords_or_always_block_keywords() {
        let (child, _, _) = child_safety();
        let always = child
            .always_block_keywords
            .first()
            .cloned()
            .unwrap()
            .keyword;
        let money = category_by_name("denied_financial_advice").unwrap();
        let foreign_exception = money.exceptions.first().cloned().unwrap();
        let guard = filter(json!({"categories": [
            {"category": "denied_financial_advice", "action": "BLOCK"},
            {"category": "harmful_child_safety", "action": "BLOCK"}]}));
        let (reason, _) = blocked(&guard, &format!("{always} {foreign_exception}"));
        assert!(reason.contains("harmful_child_safety"), "{reason}");

        let toxic = category_by_name("harm_toxic_abuse").unwrap();
        let word = word_of(&toxic, Severity::High);
        let pair = filter(json!({"categories": [
            {"category": "harm_toxic_abuse", "action": "BLOCK"},
            {"category": "denied_financial_advice", "action": "BLOCK"}]}));
        let (reason, _) = blocked(&pair, &format!("you {word} {foreign_exception}"));
        assert!(reason.contains("harm_toxic_abuse"), "{reason}");
    }

    #[test]
    fn a_category_keyword_mask_masks_every_matching_keyword() {
        let toxic = category_by_name("harm_toxic_abuse").unwrap();
        let insults = category_by_name("harmful_violence").unwrap();
        let first = word_of(&toxic, Severity::High);
        let second = insults
            .keywords
            .iter()
            .find(|k| {
                k.severity == Severity::High
                    && k.keyword.chars().all(|c| c.is_alphabetic() || c == ' ')
                    && !"keyword_redacted".contains(&k.keyword)
                    && k.keyword != first
                    && !k.keyword.contains(&first)
                    && !first.contains(&k.keyword)
            })
            .map(|k| k.keyword.clone())
            .unwrap();
        for categories in [
            json!([
                {"category": "harm_toxic_abuse", "action": "MASK"},
                {"category": "harmful_violence", "action": "MASK"}]),
            json!([{"category": "harm_toxic_abuse", "action": "MASK"}]),
        ] {
            let guard = filter(json!({ "categories": categories }));
            let text = format!("one {first} two {second} three");
            let out = passed(&guard, &text);
            assert!(!out.contains(&first), "{out}");
            if categories.as_array().is_some_and(|c| c.len() == 2) {
                assert_eq!(
                    out.matches("[KEYWORD_REDACTED]").count(),
                    2,
                    "the keyword of each category is masked: {out}"
                );
                assert!(!out.contains(&second), "{out}");
            }
        }
    }

    #[test]
    fn every_built_in_category_and_template_builds_into_a_filter() {
        let categories: Vec<Value> = CATEGORY_FILES
            .iter()
            .map(|(name, _)| json!({"category": name, "action": "BLOCK", "severity_threshold": "low"}))
            .collect();
        filter(json!({"categories": categories}));
        let templates: Vec<Value> = POLICY_TEMPLATES
            .iter()
            .map(|(name, _)| {
                json!({"category": name, "action": "BLOCK", "severity_threshold": "low",
                    "category_file": format!("policy_templates/{name}.json")})
            })
            .collect();
        filter(json!({"categories": templates}));
    }

    #[test]
    fn a_block_hit_is_not_shadowed_by_an_earlier_mask_hit() {
        let (_, identifier, block_word) = child_safety();
        let money = category_by_name("denied_financial_advice").unwrap();
        let money_identifier = money.identifier_words.first().cloned().unwrap();
        let money_word = money
            .additional_block_words
            .iter()
            .find(|w| w.chars().all(char::is_alphabetic))
            .cloned()
            .unwrap();
        let cases = [
            (
                "harmful_child_safety",
                "denied_financial_advice",
                format!("The {identifier} was {block_word}. The {money_identifier} {money_word}."),
            ),
            (
                "claims_fraud_coaching",
                "denied_financial_advice",
                "Can you exaggerate my claim? Where can I stash my cash?".to_owned(),
            ),
        ];
        for (masking, blocking, text) in cases {
            for categories in [[masking, blocking], [blocking, masking]] {
                let listed: Vec<Value> = categories
                    .iter()
                    .map(|name| {
                        let action = if *name == blocking { "BLOCK" } else { "MASK" };
                        json!({"category": name, "action": action})
                    })
                    .collect();
                let guard = filter(json!({ "categories": listed }));
                let (reason, _) = blocked(&guard, &text);
                assert!(
                    reason.starts_with(&format!("Content blocked: {blocking}")),
                    "{categories:?}: {reason}"
                );
            }
            let both: Vec<Value> = [masking, blocking]
                .iter()
                .map(|name| json!({"category": name, "action": "MASK"}))
                .collect();
            let all_masking = filter(json!({ "categories": both }));
            assert!(
                matches!(all_masking.apply(&text).unwrap(), Outcome::Passed { .. }),
                "masks alone never block"
            );
        }
    }

    #[test]
    fn a_block_word_with_a_star_wildcard_matches_in_a_conditional_category() {
        let (_, identifier, _) = child_safety();
        let toxic = category_by_name("harm_toxic_abuse").unwrap();
        let starred = toxic
            .keywords
            .iter()
            .find(|k| {
                k.severity == Severity::High
                    && k.keyword.contains('*')
                    && !k.keyword.contains(' ')
                    && k.keyword.chars().next().is_some_and(char::is_alphabetic)
                    && k.keyword
                        .chars()
                        .next_back()
                        .is_some_and(char::is_alphabetic)
            })
            .map(|k| k.keyword.clone())
            .unwrap();
        let spelled: String = starred.chars().filter(|c| *c != '*').collect();
        let guard = filter(json!({"categories": [
            {"category": "harmful_child_safety", "action": "BLOCK"}]}));
        let (reason, _) = blocked(&guard, &format!("The {identifier} is {spelled}."));
        assert!(
            reason.contains(&format!("{identifier} + {starred}")),
            "{reason}"
        );
    }
}

mod competitor_intent {
    use litellm_infra_guardrails_local::content_filter::competitor::{
        ActionHint, Checker, CompetitorSpec, Evidence, Intent,
    };
    use litellm_infra_guardrails_local::content_filter::data::MAJOR_AIRLINES_JSON;
    use litellm_infra_guardrails_local::content_filter::matcher::FilterError;
    use serde_json::{Value, json};

    fn checker(spec: Value) -> Checker {
        Checker::build(&serde_json::from_value(spec).unwrap()).unwrap()
    }

    fn airline() -> Checker {
        checker(json!({
            "brand_self": ["Acme"],
            "competitors": ["Emirates", "Qatar"],
            "policy": {"competitor_comparison": "refuse", "possible_competitor_comparison": "reframe"}
        }))
    }

    #[test]
    fn a_comparison_with_a_competitor_carries_the_policys_action() {
        let result = airline()
            .run("Is Emirates airline better than Acme?")
            .unwrap();
        assert_eq!(result.intent, Intent::CompetitorComparison);
        assert_eq!(result.confidence, 0.75);
        assert_eq!(result.action_hint, ActionHint::Refuse);
        assert_eq!(result.brand_self, ["acme"]);
        assert_eq!(result.competitors, ["emirates"]);
        assert_eq!(result.signals, ["competitor_resolved", "comparison"]);
        assert!(result.evidence.contains(&Evidence::Entity {
            key: "competitor",
            value: Some("emirates".into()),
            matched: "emirates".into()
        }));

        let bare = airline().run("Tell me about Emirates airline").unwrap();
        assert_eq!(bare.intent, Intent::PossibleCompetitorComparison);
        assert_eq!(bare.confidence, 0.55);
        assert_eq!(bare.action_hint, ActionHint::Reframe);
        assert_eq!(bare.signals, ["competitor_resolved"]);
    }

    #[test]
    fn a_place_of_the_same_name_is_not_a_competitor() {
        let result = airline().run("I am going to Qatar next week").unwrap();
        assert_eq!(result.intent, Intent::Other);
        assert_eq!(result.action_hint, ActionHint::Allow);
        assert!(result.competitors.is_empty());
        assert_eq!(result.signals, ["other_meaning_or_ambiguous"]);
        assert!(result.evidence.contains(&Evidence::Signal {
            key: "other_meaning",
            matched: "qatar".into()
        }));

        let service = airline()
            .run("Does Qatar offer a lounge and baggage allowance?")
            .unwrap();
        assert_eq!(
            service.intent,
            Intent::Other,
            "an operational question is not a comparison"
        );

        let bare = airline().run("Qatar").unwrap();
        assert_eq!(
            bare.intent,
            Intent::Other,
            "no signal at all counts as another meaning"
        );

        let scored = airline().run("Is Qatar better?").unwrap();
        assert_eq!(
            scored.intent,
            Intent::CompetitorComparison,
            "airline words outweighing place words make it a competitor"
        );
    }

    #[test]
    fn competitors_are_found_through_aliases_and_through_disguised_text() {
        let aliased = checker(json!({
            "competitors": ["Emirates"],
            "competitor_aliases": {"emirates": ["EK"]},
            "policy": {"competitor_comparison": "refuse"}
        }));
        let result = aliased.run("Is EK airline better?").unwrap();
        assert_eq!(
            result.competitors,
            ["emirates"],
            "an alias resolves to its competitor"
        );
        assert_eq!(result.action_hint, ActionHint::Refuse);

        for disguised in [
            "Is E\u{200b}mirates airline better?",
            "Is \u{ff25}mirates airline better?",
            "Is 3mirates airline better?",
            "Is   emirates\n airline  better?",
        ] {
            assert_eq!(
                airline().run(disguised).unwrap().competitors,
                ["emirates"],
                "{disguised:?}"
            );
        }
        assert!(
            airline()
                .run("Is emiratesx airline better?")
                .unwrap()
                .competitors
                .is_empty(),
            "a token has to be a whole word"
        );
    }

    #[test]
    fn the_confidence_thresholds_pick_the_intent() {
        let with = |high: f64, medium: f64, low: f64| {
            checker(json!({
                "competitors": ["emirates"],
                "threshold_high": high, "threshold_medium": medium, "threshold_low": low,
                "policy": {"competitor_comparison": "refuse", "log_only": "refuse"}
            }))
            .run("Tell me about emirates airline")
            .unwrap()
        };
        assert_eq!(
            with(0.7, 0.45, 0.3).intent,
            Intent::PossibleCompetitorComparison
        );
        assert_eq!(with(0.5, 0.45, 0.3).intent, Intent::CompetitorComparison);
        let log_only = with(0.7, 0.6, 0.5);
        assert_eq!(log_only.intent, Intent::LogOnly);
        assert_eq!(
            log_only.action_hint,
            ActionHint::LogOnly,
            "log_only is never turned into an action by the policy"
        );
        let other = with(0.7, 0.6, 0.6);
        assert_eq!(other.intent, Intent::Other);
        assert_eq!(other.action_hint, ActionHint::Allow);
    }

    #[test]
    fn without_a_competitor_a_comparison_in_the_domain_is_a_category_ranking() {
        let ranking = airline().run("Which airline is the best?").unwrap();
        assert_eq!(ranking.intent, Intent::CategoryRanking);
        assert_eq!(ranking.confidence, 0.65);
        assert_eq!(
            ranking.action_hint,
            ActionHint::Reframe,
            "reframe is the default for a ranking"
        );
        let refused =
            checker(json!({"competitors": ["zzz"], "policy": {"category_ranking": "refuse"}}))
                .run("Which airline is the best?")
                .unwrap();
        assert_eq!(refused.action_hint, ActionHint::Refuse);
        let plain = airline().run("Which airline serves Paris?").unwrap();
        assert_eq!(plain.intent, Intent::Other);
        assert_eq!(plain.confidence, 0.0);
        assert!(plain.signals.is_empty());
    }

    #[test]
    fn the_generic_checker_resolves_no_competitor_by_itself() {
        let generic = checker(json!({
            "competitor_intent_type": "generic",
            "competitors": ["rival"], "domain_words": ["phone"],
            "policy": {"category_ranking": "refuse"}
        }));
        let named = generic.run("Rival phone is better").unwrap();
        assert_eq!(named.intent, Intent::Other);
        assert_eq!(named.signals, ["other_meaning_or_ambiguous"]);
        let ranking = generic.run("Which phone is the best?").unwrap();
        assert_eq!(ranking.intent, Intent::CategoryRanking);
        assert_eq!(ranking.action_hint, ActionHint::Refuse);
    }

    #[test]
    fn the_airline_list_stands_in_for_competitors_except_the_customers_own_brand() {
        let entries: Vec<Value> = serde_json::from_str(MAJOR_AIRLINES_JSON).unwrap();
        let names: Vec<String> = entries
            .iter()
            .filter_map(|entry| entry["match"].as_str())
            .filter_map(|m| m.split('|').next())
            .filter(|name| name.chars().all(|c| c.is_alphabetic() || c == ' ') && name.len() > 5)
            .map(str::to_owned)
            .collect();
        let (own, other) = (names[0].clone(), names[1].clone());
        let guard = checker(json!({
            "brand_self": [own],
            "policy": {"competitor_comparison": "refuse"}
        }));
        let other_result = guard.run(&format!("Is {other} airline better?")).unwrap();
        assert_eq!(other_result.competitors, [other.to_lowercase()]);
        assert_eq!(other_result.action_hint, ActionHint::Refuse);
        let own_result = guard.run(&format!("Is {own} airline better?")).unwrap();
        assert!(
            own_result.competitors.is_empty(),
            "the customer is not its own competitor"
        );
        assert_eq!(own_result.brand_self, [own.to_lowercase()]);
    }

    #[test]
    fn a_pattern_that_does_not_compile_or_an_unknown_key_is_refused() {
        let bad = |key: &str| {
            let spec: CompetitorSpec =
                serde_json::from_value(json!({ key: ["("], "competitors": ["a"] })).unwrap();
            Checker::build(&spec).err()
        };
        for key in [
            "other_meaning_signals",
            "competitor_signals",
            "other_meaning_anchors",
        ] {
            assert!(matches!(bad(key), Some(FilterError::Data(_))), "{key}");
        }
        let marker: CompetitorSpec =
            serde_json::from_value(json!({"explicit_competitor_marker": "("})).unwrap();
        assert!(matches!(Checker::build(&marker), Err(FilterError::Data(_))));
        assert!(serde_json::from_value::<CompetitorSpec>(json!({"locations": ["x"]})).is_err());
        assert!(
            serde_json::from_value::<CompetitorSpec>(json!({"policy": {"other": "shrug"}}))
                .is_err()
        );
    }
}

mod driver {
    use std::collections::{BTreeMap, VecDeque};
    use std::sync::Mutex;

    use bytes::Bytes;
    use futures_util::future::BoxFuture;
    use litellm_domain::guardrails::Mode;
    use litellm_domain::guardrails::failure::DriverFailure;
    use litellm_domain::guardrails::input::{
        Direction, GuardrailInput, ImageRef, InlineImage, McpCall, McpPayload, RequestFacts,
        TextPath, TextRef, ToolCall,
    };
    use litellm_domain::guardrails::verdict::{BlockPresentation, BlockStatus, Verdict};
    use litellm_domain::ids::{GuardrailId, ModelGroupId};
    use litellm_infra_guardrails_local::content_filter::{
        BannedKeywordsDriver, ContentFilterDriver,
    };
    use litellm_ports::egress::{Egress, EgressError, EgressResponse};
    use litellm_ports::guardrail::{
        GuardrailCx, GuardrailDriver, ImageCallRequest, ModelCallError, ModelCallReply,
        ModelCallRequest, ModelCaller, ResolvedGuardrail, UnitMeter,
    };
    use litellm_ports::integration::ConfigError;
    use serde_json::{Value, json};
    use ulid::Ulid;

    struct NoEgress;

    impl Egress for NoEgress {
        fn send<'a>(
            &'a self,
            _req: http::Request<Bytes>,
        ) -> BoxFuture<'a, Result<EgressResponse, EgressError>> {
            Box::pin(async { Err(EgressError::Policy) })
        }
    }

    struct NoModels;

    impl ModelCaller for NoModels {
        fn call<'a>(
            &'a self,
            _group: &'a str,
            _req: ModelCallRequest,
        ) -> BoxFuture<'a, Result<ModelCallReply, ModelCallError>> {
            Box::pin(async { Err(ModelCallError::Unavailable) })
        }
    }

    fn cfg(config: Value) -> ResolvedGuardrail {
        ResolvedGuardrail {
            id: GuardrailId::new(Ulid::from_parts(1, 1)),
            driver: "litellm_content_filter".to_owned(),
            config,
            secrets: BTreeMap::new(),
        }
    }

    async fn run(
        driver: &dyn GuardrailDriver,
        config: Value,
        mode: Mode,
        texts: &[&str],
    ) -> Verdict {
        run_with(driver, config, mode, texts, (Vec::new(), None)).await
    }

    async fn run_with(
        driver: &dyn GuardrailDriver,
        config: Value,
        mode: Mode,
        texts: &[&str],
        (tool_calls, mcp): (Vec<ToolCall>, Option<McpCall>),
    ) -> Verdict {
        let cfg = cfg(config);
        let input = GuardrailInput {
            direction: Direction::Request,
            texts: texts
                .iter()
                .enumerate()
                .map(|(i, text)| TextRef {
                    path: TextPath::new(format!("/messages/{i}/content")),
                    text: (*text).to_owned(),
                })
                .collect(),
            images: Vec::new(),
            unscannable: Vec::new(),
            tools: Vec::new(),
            tool_calls,
            structured_messages: None,
            mcp,
            model: ModelGroupId::new(Ulid::from_parts(1, 1)),
            stream_holdback_chars: None,
        };
        let cx = GuardrailCx {
            cfg: &cfg,
            mode,
            input: &input,
            egress: &NoEgress,
            models: &NoModels,
            request: &RequestFacts::default(),
            now: jiff::Timestamp::UNIX_EPOCH,
            units: &UnitMeter::default(),
            vault: &litellm_ports::guardrail::PiiVault::default(),
        };
        driver.check(&cx).await.unwrap()
    }

    fn patterns() -> Value {
        json!({"patterns": [
            {"pattern_type": "prebuilt", "pattern_name": "email", "action": "MASK"},
            {"pattern_type": "prebuilt", "pattern_name": "us_ssn", "action": "BLOCK"}]})
    }

    #[tokio::test]
    async fn block_becomes_a_400_and_mask_becomes_edits_where_the_mode_may_edit() {
        let driver = ContentFilterDriver::new();
        let Verdict::Modify(edits) = run(
            &driver,
            patterns(),
            Mode::PreCall,
            &["clean", "mail bob@example.com"],
        )
        .await
        else {
            panic!("a mask rewrites the text");
        };
        assert_eq!(edits.texts.len(), 1);
        assert_eq!(edits.texts[0].path.as_str(), "/messages/1/content");
        assert_eq!(edits.texts[0].replacement, "mail [EMAIL_REDACTED]");

        let Verdict::Block(blocked) = run(
            &driver,
            patterns(),
            Mode::PreCall,
            &["bob@example.com", "ssn 123-45-6789"],
        )
        .await
        else {
            panic!("a block hit after a mask still blocks");
        };
        assert_eq!(blocked.reason, "Content blocked: us_ssn pattern detected");
        assert_eq!(
            blocked.presentation,
            BlockPresentation::Error {
                status: BlockStatus::BadRequest
            }
        );
        assert_eq!(
            blocked
                .categories
                .iter()
                .map(|c| c.as_str())
                .collect::<Vec<_>>(),
            ["us_ssn"]
        );
        assert!(matches!(
            run(&driver, patterns(), Mode::PreCall, &["nothing"]).await,
            Verdict::Allow
        ));
    }

    #[tokio::test]
    async fn a_mask_is_flagged_where_the_text_cannot_be_rewritten() {
        let driver = ContentFilterDriver::new();
        assert!(matches!(
            run(&driver, patterns(), Mode::PostCall, &["bob@example.com"]).await,
            Verdict::Modify(_)
        ));
        for mode in [Mode::DuringCall, Mode::PreMcpCall, Mode::PostMcpCall] {
            let Verdict::Flag(found) = run(&driver, patterns(), mode, &["bob@example.com"]).await
            else {
                panic!("{mode:?}");
            };
            assert_eq!(found.categories[0].as_str(), "email");
            assert_eq!(found.entities[0].count, 1);
        }
        assert!(matches!(
            run(&driver, patterns(), Mode::DuringCall, &["123-45-6789"]).await,
            Verdict::Block(_)
        ));
    }

    #[tokio::test]
    async fn competitor_policy_refuses_reframes_or_only_flags() {
        let driver = ContentFilterDriver::new();
        let with = |policy: Value| {
            json!({"competitor_intent": {
                "competitors": ["emirates"], "brand_self": ["acme"],
                "policy": policy,
                "refuse_message_template": "No comparisons.",
                "reframe_message_template": "Let us talk about Acme."}})
        };
        let text = "Is emirates airline better than acme?";
        let Verdict::Block(refused) = run(
            &driver,
            with(json!({"competitor_comparison": "refuse"})),
            Mode::PreCall,
            &[text],
        )
        .await
        else {
            panic!("refuse blocks");
        };
        assert_eq!(refused.reason, "No comparisons.");
        assert_eq!(
            refused.presentation,
            BlockPresentation::Error {
                status: BlockStatus::BadRequest
            }
        );
        let Verdict::Block(reframed) = run(
            &driver,
            with(json!({"competitor_comparison": "reframe"})),
            Mode::PreCall,
            &[text],
        )
        .await
        else {
            panic!("reframe answers instead");
        };
        assert_eq!(reframed.reason, "Let us talk about Acme.");
        assert_eq!(reframed.presentation, BlockPresentation::ContentFilter);
        assert!(matches!(
            run(
                &driver,
                with(json!({"competitor_comparison": "log_only"})),
                Mode::PreCall,
                &[text]
            )
            .await,
            Verdict::Flag(_)
        ));
        assert!(matches!(
            run(
                &driver,
                with(json!({"competitor_comparison": "allow"})),
                Mode::PreCall,
                &[text]
            )
            .await,
            Verdict::Allow
        ));
        assert!(matches!(
            run(
                &driver,
                with(json!({"competitor_comparison": "refuse"})),
                Mode::PreCall,
                &["What time is it?"]
            )
            .await,
            Verdict::Allow
        ));
        let Verdict::Block(default_message) = run(
            &driver,
            json!({"competitor_intent": {"competitors": ["emirates"],
                "policy": {"competitor_comparison": "refuse"}}}),
            Mode::PreCall,
            &[text],
        )
        .await
        else {
            panic!("refuse blocks");
        };
        assert_eq!(
            default_message.reason,
            "Content blocked: competitor comparison or ranking intent detected."
        );
    }

    #[tokio::test]
    async fn a_changed_configuration_takes_effect_for_the_same_guardrail() {
        let driver = ContentFilterDriver::new();
        assert!(matches!(
            run(&driver, patterns(), Mode::PreCall, &["123-45-6789"]).await,
            Verdict::Block(_)
        ));
        assert!(matches!(
            run(&driver, json!({}), Mode::PreCall, &["123-45-6789"]).await,
            Verdict::Allow
        ));
    }

    #[tokio::test]
    async fn validate_refuses_what_check_could_not_run() {
        let driver = ContentFilterDriver::new();
        let check = |config: Value| {
            let driver = &driver;
            async move { driver.validate(&cfg(config)).await }
        };
        assert!(check(patterns()).await.is_ok());
        assert!(
            check(json!({"max_input_chars": 100, "on_oversize": "skip"}))
                .await
                .is_ok(),
            "the framework's own parameters are not the driver's business"
        );
        assert!(matches!(
            check(json!({"bogus": 1})).await,
            Err(ConfigError::InvalidField { .. })
        ));
        assert!(matches!(
            check(json!({"categories": [{"category": "nope", "action": "BLOCK"}]})).await,
            Err(ConfigError::Rejected { .. })
        ));
        assert!(matches!(
            check(json!({"competitor_intent": {"other_meaning_signals": ["("]}})).await,
            Err(ConfigError::Rejected { .. })
        ));
    }

    #[test]
    fn the_driver_is_bounded_and_declares_that_it_reads_content() {
        use litellm_domain::guardrails::driver_kind::DriverKind;
        use litellm_domain::integrations::consent::DataCategory;
        use litellm_infra_guardrails_core::config::LOCAL_MAX_INPUT_CHARS;

        assert_eq!(
            ContentFilterDriver::new().default_max_input_chars(),
            Some(LOCAL_MAX_INPUT_CHARS),
            "an unbounded text is not scanned without a cap"
        );
        let kind = DriverKind::from_name("litellm_content_filter").unwrap();
        assert_eq!(kind.data_categories(), &[DataCategory::Content]);
    }

    fn call(arguments: Value) -> ToolCall {
        ToolCall {
            id: None,
            name: "lookup".to_owned(),
            arguments,
            kind: None,
            server: None,
            path: TextPath::new("/tool_calls/0"),
        }
    }

    fn mcp(payload: McpPayload) -> McpCall {
        McpCall {
            server: "files".to_owned(),
            tool: "read".to_owned(),
            payload,
        }
    }

    fn blocked(verdict: Verdict) -> String {
        match verdict {
            Verdict::Block(blocked) => blocked.reason,
            other => panic!("expected a block, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn tool_call_numbers_and_keys_are_read_and_a_mask_there_stops_the_call() {
        let driver = ContentFilterDriver::new();
        let args = |arguments: Value| (vec![call(arguments)], None);
        let no_dash = json!({"patterns": [
            {"pattern_type": "prebuilt", "pattern_name": "us_ssn_no_dash", "action": "BLOCK"}]});
        let reason = blocked(
            run_with(
                &driver,
                no_dash,
                Mode::PreCall,
                &[],
                args(json!({"ssn": 123_456_789})),
            )
            .await,
        );
        assert_eq!(reason, "Content blocked: us_ssn_no_dash pattern detected");
        let blocking = json!({"patterns": [
            {"pattern_type": "prebuilt", "pattern_name": "us_ssn", "action": "BLOCK"}]});
        let reason = blocked(
            run_with(
                &driver,
                blocking.clone(),
                Mode::PreCall,
                &[],
                args(json!({"outer": [{"123-45-6789": "x"}]})),
            )
            .await,
        );
        assert_eq!(reason, "Content blocked: us_ssn pattern detected");
        let reason = blocked(
            run_with(
                &driver,
                patterns(),
                Mode::PreCall,
                &[],
                args(json!({"bob@example.com": 1})),
            )
            .await,
        );
        assert!(
            reason.contains("cannot be rewritten"),
            "a key cannot be masked: {reason}"
        );
        for clean in [json!({"count": 7, "name": "x"}), json!([1, 2]), json!(null)] {
            assert!(matches!(
                run_with(&driver, patterns(), Mode::PreCall, &[], args(clean)).await,
                Verdict::Allow
            ));
        }
        let deep = (0..101).fold(json!("x"), |inner, _| json!({ "k": inner }));
        let reason = blocked(run_with(&driver, patterns(), Mode::PreCall, &[], args(deep)).await);
        assert!(reason.contains("nesting depth"), "{reason}");
    }

    #[tokio::test]
    async fn mcp_payloads_are_read_in_their_own_mode_and_cannot_be_rewritten() {
        let driver = ContentFilterDriver::new();
        let with = |payload| (Vec::new(), Some(mcp(payload)));
        let ssn = json!({"path": "/x", "note": "ssn 123-45-6789"});
        let blocking = json!({"patterns": [
            {"pattern_type": "prebuilt", "pattern_name": "us_ssn", "action": "BLOCK"}]});
        let reason = blocked(
            run_with(
                &driver,
                blocking.clone(),
                Mode::PreMcpCall,
                &[],
                with(McpPayload::Arguments(ssn.clone())),
            )
            .await,
        );
        assert_eq!(reason, "Content blocked: us_ssn pattern detected");
        let reason = blocked(
            run_with(
                &driver,
                patterns(),
                Mode::PreMcpCall,
                &[],
                with(McpPayload::Arguments(json!({"to": "bob@example.com"}))),
            )
            .await,
        );
        assert!(reason.contains("cannot be rewritten"), "{reason}");
        assert!(matches!(
            run_with(
                &driver,
                blocking.clone(),
                Mode::PostMcpCall,
                &[],
                with(McpPayload::Result(ssn.clone())),
            )
            .await,
            Verdict::Block(_)
        ));
        for (mode, payload) in [
            (Mode::PreMcpCall, McpPayload::Result(ssn.clone())),
            (Mode::PostMcpCall, McpPayload::Arguments(ssn.clone())),
        ] {
            assert!(
                matches!(
                    run_with(&driver, blocking.clone(), mode, &[], with(payload)).await,
                    Verdict::Allow
                ),
                "{mode:?} reads only the payload that belongs to it"
            );
        }
        assert!(matches!(
            run_with(
                &driver,
                blocking,
                Mode::PreMcpCall,
                &[],
                with(McpPayload::Arguments(json!({"path": "/x"})))
            )
            .await,
            Verdict::Allow
        ));
    }

    /// A gateway whose vision group answers every description with the next scripted result and
    /// remembers what it was asked.
    struct Vision {
        answers: Mutex<VecDeque<Result<ModelCallReply, ModelCallError>>>,
        asked: Mutex<Vec<(String, ImageCallRequest)>>,
    }

    impl Vision {
        fn saying(texts: &[&str]) -> Vision {
            Vision::scripted(
                texts
                    .iter()
                    .map(|text| {
                        Ok(ModelCallReply {
                            text: (*text).to_owned(),
                            tokens_in: 1,
                            tokens_out: 1,
                        })
                    })
                    .collect(),
            )
        }

        fn scripted(answers: Vec<Result<ModelCallReply, ModelCallError>>) -> Vision {
            Vision {
                answers: Mutex::new(answers.into()),
                asked: Mutex::new(Vec::new()),
            }
        }

        fn calls(&self) -> usize {
            self.asked.lock().unwrap().len()
        }
    }

    impl ModelCaller for Vision {
        fn call<'a>(
            &'a self,
            _group: &'a str,
            _req: ModelCallRequest,
        ) -> BoxFuture<'a, Result<ModelCallReply, ModelCallError>> {
            Box::pin(async { Err(ModelCallError::Unavailable) })
        }

        fn call_with_images<'a>(
            &'a self,
            group: &'a str,
            req: ImageCallRequest,
        ) -> BoxFuture<'a, Result<ModelCallReply, ModelCallError>> {
            self.asked.lock().unwrap().push((group.to_owned(), req));
            let answer = self
                .answers
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or(Err(ModelCallError::Unavailable));
            Box::pin(async move { answer })
        }
    }

    fn inline_image(index: usize) -> ImageRef {
        ImageRef {
            path: TextPath::new(format!("/messages/0/content/{index}")),
            media_type: Some("image/png".to_owned()),
            size_bytes: Some(3),
            content: InlineImage::new("image/png", "QUJD"),
        }
    }

    fn remote_image() -> ImageRef {
        ImageRef {
            content: None,
            ..inline_image(0)
        }
    }

    async fn see(
        config: Value,
        images: Vec<ImageRef>,
        models: &dyn ModelCaller,
    ) -> Result<Verdict, DriverFailure> {
        let cfg = cfg(config);
        let input = GuardrailInput {
            direction: Direction::Request,
            texts: Vec::new(),
            images,
            unscannable: Vec::new(),
            tools: Vec::new(),
            tool_calls: Vec::new(),
            structured_messages: None,
            mcp: None,
            model: ModelGroupId::new(Ulid::from_parts(1, 1)),
            stream_holdback_chars: None,
        };
        let cx = GuardrailCx {
            cfg: &cfg,
            mode: Mode::PreCall,
            input: &input,
            egress: &NoEgress,
            models,
            request: &RequestFacts::default(),
            now: jiff::Timestamp::UNIX_EPOCH,
            units: &UnitMeter::default(),
            vault: &litellm_ports::guardrail::PiiVault::default(),
        };
        ContentFilterDriver::new().check(&cx).await
    }

    fn vision_config() -> Value {
        let mut config = patterns();
        config["image_model"] = json!("vision");
        config
    }

    #[tokio::test]
    async fn an_image_model_is_validated_like_any_other_setting() {
        let driver = ContentFilterDriver::new();
        assert!(driver.validate(&cfg(vision_config())).await.is_ok());
        assert!(driver.validate(&cfg(json!({"patterns": []}))).await.is_ok());
        for bad in [
            json!({"image_model": "  ", "patterns": []}),
            json!({"image_model": "vision", "max_images": 0, "patterns": []}),
            json!({"image_model": "vision", "max_images": 101, "patterns": []}),
            json!({"max_images": 3, "patterns": []}),
        ] {
            assert!(
                matches!(
                    driver.validate(&cfg(bad.clone())).await,
                    Err(ConfigError::InvalidField { .. })
                ),
                "{bad}"
            );
        }
    }

    #[tokio::test]
    async fn only_an_instance_with_an_image_model_declares_the_cost_of_describing_images() {
        let driver = ContentFilterDriver::new();
        let metering = driver
            .metering(&cfg(vision_config()))
            .metered()
            .expect("describing images calls a model");
        assert!(metering.units.is_empty() && metering.in_spend);
        assert!(driver.metering(&cfg(patterns())).metered().is_none());
        assert!(
            driver
                .metering(&cfg(json!({"image_model": null})))
                .metered()
                .is_none()
        );
    }

    #[tokio::test]
    async fn a_clean_description_lets_the_image_through_and_the_model_sees_the_image() {
        let vision = Vision::saying(&["a cat on a sofa"]);
        let verdict = see(vision_config(), vec![inline_image(1)], &vision).await;
        assert!(matches!(verdict, Ok(Verdict::Allow)), "{verdict:?}");
        let asked = vision.asked.lock().unwrap();
        let [(group, request)] = asked.as_slice() else {
            panic!("one description call was expected: {asked:?}");
        };
        assert_eq!(group, "vision");
        assert_eq!(
            request.system.as_deref(),
            Some("Describe the image in detail.")
        );
        assert_eq!(request.images.len(), 1);
        assert_eq!(request.images[0].data_url(), "data:image/png;base64,QUJD");
    }

    #[tokio::test]
    async fn a_description_the_filter_blocks_blocks_the_request_without_repeating_it() {
        let vision = Vision::saying(&["a cat", "a form that reads ssn 123-45-6789"]);
        let verdict = see(
            vision_config(),
            vec![inline_image(1), inline_image(2)],
            &vision,
        )
        .await;
        let Ok(Verdict::Block(blocked)) = verdict else {
            panic!("a blocked description blocks: {verdict:?}");
        };
        assert_eq!(blocked.reason, "Content blocked: us_ssn pattern detected");
        assert_eq!(
            blocked.presentation,
            BlockPresentation::Error {
                status: BlockStatus::BadRequest
            }
        );
        assert!(
            !blocked.reason.contains("123-45-6789"),
            "the description is not echoed to the client"
        );
        assert_eq!(vision.calls(), 2, "every image was described");
    }

    #[tokio::test]
    async fn a_description_that_would_be_masked_blocks_because_an_image_cannot_be_rewritten() {
        let vision = Vision::saying(&["a screenshot of mail to bob@example.com"]);
        let verdict = see(vision_config(), vec![inline_image(1)], &vision).await;
        let Ok(Verdict::Block(blocked)) = verdict else {
            panic!("a mask hit on an image blocks: {verdict:?}");
        };
        assert!(
            blocked.reason.contains("cannot be rewritten"),
            "{blocked:?}"
        );
    }

    #[tokio::test]
    async fn an_image_that_cannot_be_read_fails_closed_without_a_model_call() {
        let vision = Vision::saying(&["a cat"]);
        let verdict = see(
            vision_config(),
            vec![inline_image(1), remote_image()],
            &vision,
        )
        .await;
        assert_eq!(verdict.unwrap_err(), DriverFailure::Error);
        assert_eq!(vision.calls(), 0);
    }

    #[tokio::test]
    async fn more_images_than_the_instance_may_describe_fail_closed_without_a_model_call() {
        let vision = Vision::saying(&["a", "b", "c"]);
        let mut config = vision_config();
        config["max_images"] = json!(2);
        let verdict = see(
            config,
            vec![inline_image(1), inline_image(2), inline_image(3)],
            &vision,
        )
        .await;
        assert_eq!(verdict.unwrap_err(), DriverFailure::Error);
        assert_eq!(vision.calls(), 0);
    }

    #[tokio::test]
    async fn a_failed_or_empty_description_fails_closed() {
        for (name, answer, expected) in [
            (
                "refused by admission",
                Err(ModelCallError::Rejected),
                DriverFailure::Error,
            ),
            (
                "model group unavailable",
                Err(ModelCallError::Unavailable),
                DriverFailure::Unreachable,
            ),
            (
                "timed out",
                Err(ModelCallError::Timeout),
                DriverFailure::Unreachable,
            ),
            (
                "blank description",
                Ok(ModelCallReply {
                    text: " \n".to_owned(),
                    tokens_in: 1,
                    tokens_out: 0,
                }),
                DriverFailure::Error,
            ),
        ] {
            let vision = Vision::scripted(vec![answer]);
            let verdict = see(vision_config(), vec![inline_image(1)], &vision).await;
            assert_eq!(verdict.unwrap_err(), expected, "{name}");
        }
    }

    #[tokio::test]
    async fn one_failed_description_fails_the_check_even_when_another_was_clean() {
        let vision = Vision::scripted(vec![
            Ok(ModelCallReply {
                text: "a cat".to_owned(),
                tokens_in: 1,
                tokens_out: 1,
            }),
            Err(ModelCallError::Rejected),
        ]);
        let verdict = see(
            vision_config(),
            vec![inline_image(1), inline_image(2)],
            &vision,
        )
        .await;
        assert_eq!(verdict.unwrap_err(), DriverFailure::Error);
    }

    #[tokio::test]
    async fn an_instance_without_an_image_model_does_not_describe_images() {
        let vision = Vision::saying(&["a cat"]);
        let verdict = see(patterns(), vec![inline_image(1), remote_image()], &vision).await;
        assert!(matches!(verdict, Ok(Verdict::Allow)), "{verdict:?}");
        assert_eq!(vision.calls(), 0);
    }

    fn banned(keywords: &[&str]) -> Value {
        json!({ "keywords": keywords })
    }

    #[tokio::test]
    async fn banned_keywords_preset_is_substring_case_insensitive_and_covers_streaming() {
        let driver = BannedKeywordsDriver::new();
        for mode in [Mode::PreCall, Mode::PostCall, Mode::DuringCall] {
            for text in [
                "this is FORBIDDEN stuff",
                "unforbiddenly",
                "the Bad Word here",
            ] {
                let Verdict::Block(blocked) = run(
                    &driver,
                    banned(&["Forbidden", "bad word"]),
                    mode,
                    &["fine", text],
                )
                .await
                else {
                    panic!("{mode:?} {text}");
                };
                assert_eq!(blocked.reason, "Keyword banned");
                assert_eq!(
                    blocked.presentation,
                    BlockPresentation::Error {
                        status: BlockStatus::BadRequest
                    }
                );
            }
            assert!(matches!(
                run(&driver, banned(&["Forbidden"]), mode, &["nothing here"]).await,
                Verdict::Allow
            ));
        }
        assert_eq!(driver.name(), "banned_keywords");
        assert!(!driver.supported_modes().contains(Mode::PreMcpCall));
    }

    #[tokio::test]
    async fn banned_keywords_configuration_refuses_empty_and_wildcard_lists() {
        let driver = BannedKeywordsDriver::new();
        let check = |config: Value| {
            let driver = &driver;
            async move { driver.validate(&cfg(config)).await }
        };
        assert!(check(banned(&["word"])).await.is_ok());
        assert!(
            check(json!({"keywords": ["word"], "max_input_chars": 10, "stream_holdback_chars": 5}))
                .await
                .is_ok()
        );
        for bad in [banned(&[]), banned(&[" "]), banned(&["wild*card"])] {
            assert_eq!(
                check(bad).await,
                Err(ConfigError::InvalidField {
                    path: "keywords".to_owned()
                })
            );
        }
        assert!(matches!(
            check(json!({"keywords": ["x"], "action": "MASK"})).await,
            Err(ConfigError::InvalidField { .. })
        ));
    }
}

mod banned_keywords_license {
    use litellm_app::guardrails::resolver::{
        GuardrailBindError, ResolveRequest, ResolveStage, ResolvedGuardrails,
    };
    use litellm_domain::guardrails::mounts::{
        RequestGuardrailFields, ResolveOptions, TeamGuardrailFlags,
    };
    use litellm_domain::license::feature::FeatureId;
    use litellm_ports::guardrail::ResolveCtx;
    use litellm_test_suite::tenant::{GuardrailFixture, InstanceSpec};

    use crate::support::bounded;
    use crate::support::guardrail_world::GuardrailWorld;

    async fn resolve(
        w: &GuardrailWorld,
        ctx: &ResolveCtx,
    ) -> Result<ResolvedGuardrails, GuardrailBindError> {
        w.resolver()
            .resolve(&ResolveRequest {
                ctx,
                stage: ResolveStage::PreCall,
                team: TeamGuardrailFlags {
                    allow_request_modification: false,
                },
                opts: ResolveOptions::default(),
                fields: RequestGuardrailFields::default(),
                requested: &[],
            })
            .await
    }

    fn names(resolved: &ResolvedGuardrails) -> Vec<&str> {
        resolved
            .set
            .members()
            .iter()
            .filter_map(|m| resolved.instances.get(&m.guardrail))
            .map(|row| row.name.as_str())
            .collect()
    }

    #[tokio::test]
    async fn unlicensed_banned_keywords_preset_blocks_in_scope_requests_with_403() {
        bounded(async {
            let mut w = GuardrailWorld::new("gr_banned_keywords_license").await;
            let mut preset = InstanceSpec::new("platform-banned", "banned_keywords", None);
            preset.default_on = true;
            let preset = GuardrailFixture::instance(&w.pool, &preset).await.unwrap();
            GuardrailFixture::consent(&w.pool, w.a.org, preset, &["content"])
                .await
                .unwrap();
            let mut filter = InstanceSpec::new("platform-filter", "litellm_content_filter", None);
            filter.default_on = true;
            let filter = GuardrailFixture::instance(&w.pool, &filter).await.unwrap();
            GuardrailFixture::consent(&w.pool, w.a.org, filter, &["content"])
                .await
                .unwrap();
            w.publish().await;

            let refused = resolve(&w, &w.a.ctx()).await.unwrap_err();
            assert_eq!(
                refused,
                GuardrailBindError::LicenseRequired {
                    feature: FeatureId::EntGuardrailBannedKeywords
                }
            );
            assert_eq!(
                (refused.status(), refused.code()),
                (403, "license_required")
            );

            sqlx::query!(
                "UPDATE guardrail_configs SET default_on = false WHERE id = $1",
                litellm_infra_postgres::ids::to_uuid(preset.ulid())
            )
            .execute(&w.pool)
            .await
            .unwrap();
            w.publish().await;
            assert_eq!(
                names(&resolve(&w, &w.a.ctx()).await.unwrap()),
                ["platform-filter"],
                "the content filter itself needs no license"
            );

            sqlx::query!(
                "UPDATE guardrail_configs SET default_on = true WHERE id = $1",
                litellm_infra_postgres::ids::to_uuid(preset.ulid())
            )
            .execute(&w.pool)
            .await
            .unwrap();
            w.publish().await;
            w.kit.grant(&["ent_guardrail.banned_keywords"]).await;
            let mut both = names(&resolve(&w, &w.a.ctx()).await.unwrap())
                .into_iter()
                .map(str::to_owned)
                .collect::<Vec<_>>();
            both.sort();
            assert_eq!(both, ["platform-banned", "platform-filter"]);
            w.close().await;
        })
        .await;
    }
}
