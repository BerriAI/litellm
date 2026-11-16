use std::collections::{BTreeMap, BTreeSet};

use litellm_infra_guardrails_local::content_filter::data::{
    Action, CATEGORY_FILES, DataError, PATTERNS_JSON, PATTERNS_VERSION, POLICY_TEMPLATES, Severity,
    builtin_patterns, category_by_name, category_from_file, category_from_json, compile,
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
        .chain([("patterns.json".to_owned(), PATTERNS_JSON)]);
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
