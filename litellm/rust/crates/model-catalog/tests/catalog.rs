use std::collections::BTreeSet;

use litellm_model_catalog::{
    BUNDLED_MODEL_COUNT, BUNDLED_REGISTRY, Catalog, Error, ErrorKind, IntegrityLimits, Mode, Model,
    Rejects, Written,
};
use rstest::{fixture, rstest};
use serde_json::{Map, Value, json};

const ALPHA_FIXTURE: &[u8] = br#"{
    "sample_spec":{"explanation":"example","input_cost_per_token":"not checked"},
    "fallback_generalizations":{"rules":[{"name":"family","pattern":"^new-","model_info":{"mode":"chat"}}]},
    "Alpha":{"litellm_provider":"test","aliases":["short"],"price":0,"enabled":false,
             "optional":null,"unknown":{"nested":[1,{"x":true}]}}
}"#;

#[fixture]
fn fixture_catalog() -> Catalog {
    Catalog::parse(ALPHA_FIXTURE).unwrap().value
}

fn loaded(document: Value) -> litellm_model_catalog::Loaded<Catalog> {
    Catalog::parse(document.to_string().as_bytes()).unwrap()
}

fn catalog(document: Value) -> Catalog {
    loaded(document).value
}

fn utf16(text: &[u8], mark: [u8; 2], bytes: fn(u16) -> [u8; 2]) -> Vec<u8> {
    mark.into_iter()
        .chain(text.iter().flat_map(|byte| bytes(u16::from(*byte))))
        .collect()
}

fn written(catalog: &Catalog) -> String {
    let document: Map<String, Value> = catalog
        .entries_as_written()
        .map(|(key, value)| {
            let value = match value {
                Written::Entry(fields) => serde_json::to_value(fields).unwrap(),
                Written::Section(value) => value.clone(),
            };
            (key.to_owned(), value)
        })
        .collect();
    serde_json::to_string(&document).unwrap()
}

fn report(error: &Error) -> String {
    litellm_error::Report::new(error).to_string()
}

fn error_text(document: Value) -> Vec<String> {
    loaded(document).errors.iter().map(report).collect()
}

#[rstest]
#[case::decisions("decisions", Mode::Decisions)]
#[case::three_d_generation("3d_generation", Mode::ThreeDGeneration)]
fn parses_modes(#[case] mode: &str, #[case] expected: Mode) {
    let catalog = catalog(json!({"Test": {"litellm_provider": "test", "mode": mode}}));
    let model = Model::from_fields(catalog.lookup("Test").unwrap().entry.fields()).unwrap();
    assert_eq!(model.attributes.mode, Some(expected));
    assert_eq!(serde_json::to_value(expected).unwrap(), json!(mode));
}

#[rstest]
fn a_minimum_billed_input_token_count_is_read_and_mergeable() {
    let document = json!({
        "fallback_generalizations": {"rules": [{"name": "family", "pattern": "^new-", "model_info": {}}]},
        "Test": {"litellm_provider": "test", "min_billed_input_tokens": 600}
    });
    let problems: Vec<String> = Catalog::problems(document.to_string().as_bytes())
        .iter()
        .map(report)
        .collect();
    assert!(problems.is_empty(), "{problems:#?}");
    let catalog = catalog(document);
    let model = Model::from_fields(catalog.lookup("Test").unwrap().entry.fields()).unwrap();
    assert_eq!(model.attributes.min_billed_input_tokens, Some(600));
}

#[rstest]
fn a_shared_context_window_is_read_and_mergeable() {
    let document = json!({
        "fallback_generalizations": {"rules": [{"name": "family", "pattern": "^new-", "model_info": {}}]},
        "Test": {"litellm_provider": "test", "max_context_tokens": 1048576}
    });
    let problems: Vec<String> = Catalog::problems(document.to_string().as_bytes())
        .iter()
        .map(report)
        .collect();
    assert!(problems.is_empty(), "{problems:#?}");
    let catalog = catalog(document);
    let model = Model::from_fields(catalog.lookup("Test").unwrap().entry.fields()).unwrap();
    assert_eq!(model.attributes.max_context_tokens, Some(1048576));
}

#[rstest]
fn a_negative_shared_context_window_is_reported_on_its_row() {
    let problems =
        error_text(json!({"Test": {"litellm_provider": "test", "max_context_tokens": -1}}));
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert!(problems[0].starts_with("Test.max_context_tokens: invalid value"));
}

#[rstest]
fn a_negative_minimum_billed_input_token_count_is_reported_on_its_row() {
    let problems =
        error_text(json!({"Test": {"litellm_provider": "test", "min_billed_input_tokens": -1}}));
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert!(problems[0].starts_with("Test.min_billed_input_tokens: invalid value"));
}

#[rstest]
fn per_turn_framing_counts_are_read_and_mergeable() {
    let document = json!({
        "fallback_generalizations": {"rules": [{"name": "family", "pattern": "^new-", "model_info": {}}]},
        "Test": {
            "litellm_provider": "test",
            "token_count_user_turn_framing": 3,
            "token_count_tool_call_framing": 22
        }
    });
    let problems: Vec<String> = Catalog::problems(document.to_string().as_bytes())
        .iter()
        .map(report)
        .collect();
    assert!(problems.is_empty(), "{problems:#?}");
    let catalog = catalog(document);
    let model = Model::from_fields(catalog.lookup("Test").unwrap().entry.fields()).unwrap();
    assert_eq!(model.attributes.token_count_user_turn_framing, Some(3));
    assert_eq!(model.attributes.token_count_tool_call_framing, Some(22));
}

#[rstest]
#[case::negative_user_turn("token_count_user_turn_framing", json!(-1))]
#[case::user_turn_as_text("token_count_user_turn_framing", json!("19"))]
#[case::fractional_user_turn("token_count_user_turn_framing", json!(1.5))]
#[case::user_turn_as_a_flag("token_count_user_turn_framing", json!(true))]
#[case::negative_tool_call("token_count_tool_call_framing", json!(-1))]
#[case::tool_call_as_text("token_count_tool_call_framing", json!("22"))]
#[case::fractional_tool_call("token_count_tool_call_framing", json!(1.5))]
#[case::tool_call_as_a_flag("token_count_tool_call_framing", json!(true))]
fn a_per_turn_framing_count_that_is_not_a_whole_number_fails_the_registry_check(
    #[case] key: &str,
    #[case] value: Value,
) {
    let document = json!({
        "fallback_generalizations": {"rules": [{"name": "family", "pattern": "^new-", "model_info": {}}]},
        "Test": {"litellm_provider": "test", key: value}
    });
    let problems: Vec<String> = Catalog::problems(document.to_string().as_bytes())
        .iter()
        .map(report)
        .collect();
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert!(
        problems[0].starts_with(&format!("Test.{key}: invalid value")),
        "{problems:?}"
    );
}

#[rstest]
fn unknown_keys_are_kept_raw_and_listed_as_unrecognized(fixture_catalog: Catalog) {
    let entry = fixture_catalog.lookup("Alpha").unwrap().entry;
    assert_eq!(
        entry.field("unknown"),
        Some(&json!({"nested":[1,{"x":true}]}))
    );
    assert_eq!(
        Model::from_fields(entry.fields())
            .unwrap()
            .unrecognized
            .into_iter()
            .collect::<BTreeSet<_>>(),
        BTreeSet::from(["enabled", "price", "unknown"].map(String::from))
    );
}

#[rstest]
fn sections_aliases_and_raw_fields_are_read_in_their_document_views(fixture_catalog: Catalog) {
    let found = fixture_catalog.lookup("SHORT").unwrap();
    assert_eq!(found.canonical_key, "Alpha");
    assert_eq!(found.matched_key, "short");
    assert_eq!(found.entry.field("optional"), Some(&json!(null)));
    assert_eq!(found.entry.field("aliases"), Some(&json!(["short"])));
    assert_eq!(
        fixture_catalog.sample_spec(),
        Some(&json!({"explanation":"example","input_cost_per_token":"not checked"}))
    );
    assert_eq!(fixture_catalog.fallback_rules().unwrap()[0].name, "family");
    assert_eq!(fixture_catalog.model_count(), 1);
    assert_eq!(
        fixture_catalog
            .served_entries()
            .map(|(key, _)| key)
            .collect::<Vec<_>>(),
        ["Alpha", "short"]
    );
}

#[rstest]
fn a_bad_entry_is_reported_by_model_and_key_and_kept_raw() {
    let parsed = loaded(json!({
        "Good": {"litellm_provider": "test"},
        "Bad": {"litellm_provider": "test", "mode": "chatt", "input_cost_per_token": "free"},
        "Worse": {"mode": "chat"}
    }));
    let catalog = parsed.value;
    let problems: Vec<String> = parsed.errors.iter().map(report).collect();
    assert_eq!(problems.len(), 3, "{problems:?}");
    assert!(problems[0].starts_with("Bad.mode: invalid value: unknown variant `chatt`"));
    assert!(problems[1].starts_with("Bad.input_cost_per_token: invalid value"));
    assert_eq!(problems[2], "Worse.litellm_provider: required");
    assert!(Model::from_fields(catalog.lookup("Good").unwrap().entry.fields()).is_ok());
    assert!(Model::from_fields(catalog.lookup("Bad").unwrap().entry.fields()).is_err());
    assert_eq!(catalog.model_count(), 3);
    assert!(
        parsed
            .errors
            .iter()
            .find(|error| error.rejects() == Rejects::Document)
            .is_none()
    );
}

#[rstest]
#[case::alias_names_a_model(
    json!({"First": {"litellm_provider": "t", "aliases": ["Second"]}, "Second": {"litellm_provider": "t"}}),
    r#"First: alias "Second" is already a model name"#
)]
#[case::alias_claimed_twice(
    json!({"First": {"litellm_provider": "t", "aliases": ["shared"]}, "Second": {"litellm_provider": "t", "aliases": ["shared"]}}),
    r#"Second: alias "shared" already belongs to First"#
)]
#[case::alias_of_target_missing(
    json!({"Real": {"litellm_provider": "t"}, "ghost-latest": {"alias_of": "Ghost"}}),
    r#"ghost-latest: alias_of "Ghost" is not a model name"#
)]
#[case::alias_of_row_with_other_fields(
    json!({"Real": {"litellm_provider": "t"}, "real-latest": {"alias_of": "Real", "mode": "chat"}}),
    "real-latest.mode: an alias_of row carries no other field"
)]
#[case::alias_of_claimed_by_a_list(
    json!({"Real": {"litellm_provider": "t"}, "real-latest": {"alias_of": "Real"}, "Other": {"litellm_provider": "t", "aliases": ["real-latest"]}}),
    r#"real-latest: alias "real-latest" already belongs to Other"#
)]
#[case::aliases_not_a_list(
    json!({"a": {"litellm_provider": "t", "aliases": "bad"}}),
    "a.aliases: invalid value: invalid type: string \"bad\", expected a sequence"
)]
#[case::entry_not_object(
    json!({"a": 1, "valid": {"litellm_provider": "test"}}),
    "a: must be a JSON object"
)]
#[case::fallback_rules_missing(
    json!({"fallback_generalizations": {}, "a": {"litellm_provider": "t"}}),
    "fallback_generalizations: invalid value: missing field `rules`"
)]
#[case::unknown_timezone(
    json!({"a": {"litellm_provider": "t", "off_peak_pricing": {
        "windows": [{"hours_utc": "00:00-01:00"}],
        "weekday_timezone": "Not/AZone",
        "input_cost_per_token": 1e-6
    }}}),
    r#"a.off_peak_pricing.weekday_timezone: "Not/AZone" is not an IANA time zone"#
)]
fn document_level_problems_are_reported(#[case] document: Value, #[case] expected: &str) {
    assert_eq!(error_text(document), [expected]);
}

#[rstest]
fn escaped_row_paths_and_row_validation_share_the_parse_rules() {
    let document = json!({
        "open/router~v1": {"litellm_provider": "test", "input_cost_per_token": -1}
    });
    let parsed = loaded(document);
    let fields = parsed
        .value
        .lookup("open/router~v1")
        .unwrap()
        .entry
        .fields();
    let row_errors = Catalog::row_errors("open/router~v1", fields);
    assert_eq!(
        row_errors
            .iter()
            .map(|error| (error.path(), report(error)))
            .collect::<Vec<_>>(),
        parsed
            .errors
            .iter()
            .map(|error| (error.path(), report(error)))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        row_errors[0].path(),
        "/open~1router~0v1/input_cost_per_token"
    );
    assert!(row_errors[0].kind() == ErrorKind::Invalid);
}

#[rstest]
fn malformed_fallback_is_collected_while_models_are_read() {
    let parsed = loaded(json!({
        "fallback_generalizations": {"rules": "bad"},
        "a": {"litellm_provider": "test"}
    }));
    assert_eq!(parsed.value.model_count(), 1);
    assert_eq!(parsed.errors.len(), 1);
    assert_eq!(parsed.errors[0].path(), "/fallback_generalizations");
}

#[rstest]
fn rejected_rows_and_their_aliases_are_removed_without_disturbing_written_order() {
    let body = r#"{"before":{"litellm_provider":"test","aliases":["before-alias"]},"bad":{"litellm_provider":"test","aliases":["bad-alias"],"mode":"chatt"},"not-object":4,"sample_spec":{"keep":true},"after":{"litellm_provider":"test"}}"#;
    let parsed = Catalog::parse(body.as_bytes()).unwrap();
    let (catalog, removed) = parsed.value.without_rejected(&parsed.errors);

    assert_eq!(removed.len(), 2);
    assert_eq!(
        catalog.lookup("before-alias").unwrap().canonical_key,
        "before"
    );
    assert_eq!(
        catalog.lookup("BEFORE-ALIAS").unwrap().matched_key,
        "before-alias"
    );
    assert!(catalog.lookup("bad").is_none());
    assert!(catalog.lookup("BAD").is_none());
    assert!(catalog.lookup("Bad-Alias").is_none());
    assert_eq!(catalog.model_count(), 2);
    assert_eq!(
        written(&catalog),
        r#"{"before":{"litellm_provider":"test","aliases":["before-alias"]},"sample_spec":{"keep":true},"after":{"litellm_provider":"test"}}"#
    );
}

#[rstest]
fn invalid_empty_key_rows_are_removed() {
    let parsed = loaded(json!({
        "": {"litellm_provider": "test", "mode": "chatt"},
        "good": {"litellm_provider": "test"}
    }));
    assert_eq!(parsed.errors[0].path(), "//mode");

    let (catalog, removed) = parsed.value.without_rejected(&parsed.errors);
    assert_eq!(catalog.model_count(), 1);
    assert!(catalog.lookup("").is_none());
    assert!(catalog.lookup("good").is_some());
    assert_eq!(removed.len(), 1);
}

#[rstest]
fn timezone_errors_reject_providerless_rows_without_rejecting_other_providerless_rows() {
    let parsed = loaded(json!({
        "good": {"mode": "chat"},
        "bad": {"off_peak_pricing": {
            "windows": [{"hours_utc": "00:00-01:00"}],
            "weekday_timezone": "Not/AZone",
            "input_cost_per_token": 1e-6
        }}
    }));
    assert_eq!(parsed.errors.len(), 3);
    assert!(
        parsed
            .errors
            .iter()
            .any(|error| error.kind() == ErrorKind::UnknownTimezone)
    );

    let (catalog, removed) = parsed.value.without_rejected(&parsed.errors);
    assert_eq!(catalog.model_count(), 1);
    assert!(catalog.lookup("good").is_some());
    assert!(catalog.lookup("bad").is_none());
    assert_eq!(removed.len(), 2);
}

#[rstest]
fn bundled_per_row_errors_match_document_errors() {
    let parsed = Catalog::parse(BUNDLED_REGISTRY).unwrap();
    let row_errors: Vec<_> = parsed
        .value
        .entries_as_written()
        .flat_map(|(key, written)| match written {
            Written::Entry(fields) => Catalog::row_errors(key, fields),
            Written::Section(_) => Vec::new(),
        })
        .map(|error| (error.path().to_owned(), report(&error)))
        .collect();
    let document_errors: Vec<_> = parsed
        .errors
        .iter()
        .map(|error| (error.path().to_owned(), report(error)))
        .collect();

    assert_eq!(row_errors, document_errors);
}

#[rstest]
fn three_hundred_rows_filter_one_row_with_two_invalid_prices() {
    let valid_rows: Map<String, Value> = (0..299)
        .map(|index| {
            (
                format!("valid-{index:03}"),
                json!({"litellm_provider": "test"}),
            )
        })
        .collect();
    let mut document = valid_rows;
    document.insert(
        "bad".to_owned(),
        json!({
            "litellm_provider": "test",
            "input_cost_per_token": -1,
            "output_cost_per_token": -1
        }),
    );
    let parsed = Catalog::parse(serde_json::to_vec(&document).unwrap().as_slice()).unwrap();
    assert_eq!(parsed.value.model_count(), 300);
    assert_eq!(parsed.errors.len(), 2);

    let (catalog, removed) = parsed.value.without_rejected(&parsed.errors);
    assert_eq!(catalog.model_count(), 299);
    assert_eq!(removed.len(), 2);
}

#[rstest]
fn integrity_limits_count_canonical_models_not_aliases() {
    let fetched = catalog(json!({"a": {"litellm_provider": "t", "aliases": ["b", "c"]}}));
    assert!(
        fetched
            .check_size(2, IntegrityLimits::new(1, 0.5).unwrap())
            .is_ok()
    );
    assert_eq!(
        fetched
            .check_size(3, IntegrityLimits::new(1, 0.5).unwrap())
            .unwrap_err()
            .kind(),
        ErrorKind::Shrunk
    );
    assert_eq!(
        fetched
            .check_size(2, IntegrityLimits::new(2, 0.5).unwrap())
            .unwrap_err()
            .kind(),
        ErrorKind::BelowMinimum
    );
}

#[rstest]
#[case::empty(b"{}", "empty")]
#[case::only_sections(br#"{"sample_spec":{}}"#, "empty")]
#[case::invalid_json(b"{", "json")]
#[case::array_root_is_json_error(b"[]", "json")]
fn malformed_documents_are_rejected_whole(#[case] body: &[u8], #[case] kind: &str) {
    let error = Catalog::parse(body).unwrap_err();
    assert_eq!(error.rejects(), Rejects::Document);
    assert_eq!(<&str>::from(error.kind()), kind);
}

#[rstest]
fn written_is_the_document_in_order_including_sections_and_bad_entries() {
    let body = concat!(
        r#"{"b":{"litellm_provider":"t","z":1,"a":null},"sample_spec":{"x":"y"},"n":4,"#,
        r#""fallback_generalizations":{"rules":"bad"},"a":{"mode":"chatt","price":1.0}}"#
    );
    let catalog = Catalog::parse(body.as_bytes()).unwrap().value;
    assert_eq!(written(&catalog), body);
    assert_eq!(catalog.model_count(), 2);
}

#[rstest]
fn the_bundled_registry_has_no_problems() {
    let problems: Vec<_> = Catalog::problems(BUNDLED_REGISTRY)
        .iter()
        .map(report)
        .collect();
    assert!(problems.is_empty(), "{problems:#?}");
    const REFERENCE_MODEL_COUNT: usize = 4303;
    let catalog = Catalog::parse(BUNDLED_REGISTRY).unwrap().value;
    assert!(catalog.model_count() as f64 >= REFERENCE_MODEL_COUNT as f64 * 0.9);
}

#[rstest]
fn the_bundled_registry_is_written_back_as_it_was_read() {
    let document: Value = serde_json::from_slice(BUNDLED_REGISTRY).unwrap();
    assert_eq!(
        written(&Catalog::parse(BUNDLED_REGISTRY).unwrap().value),
        serde_json::to_string(&document).unwrap()
    );
}

#[rstest]
fn a_bad_value_keeps_its_json_error_as_the_source_and_names_its_key_and_field() {
    let parsed =
        loaded(json!({"open/router": {"litellm_provider": "t", "input_cost_per_token": "free"}}));
    let error = &parsed.errors[0];
    let cause = litellm_error::find::<serde_json::Error>(error)
        .expect("the JSON error is in the chain")
        .to_string();
    assert_eq!(report(error).matches(&cause).count(), 1);
    assert!(!error.to_string().contains(&cause));
    assert_eq!(error.key().as_deref(), Some("open/router"));
    assert_eq!(error.field().as_deref(), Some("input_cost_per_token"));
}

#[rstest]
fn an_alias_of_row_is_served_as_its_target_and_written_as_itself() {
    let catalog = catalog(json!({
        "Real": {"litellm_provider": "t", "input_cost_per_token": 1e-6},
        "real-latest": {"alias_of": "Real"},
        "After": {"litellm_provider": "t"}
    }));
    let found = catalog.lookup("REAL-LATEST").unwrap();
    assert_eq!(
        (found.matched_key, found.canonical_key),
        ("real-latest", "Real")
    );
    assert_eq!(
        found.entry.field("input_cost_per_token"),
        Some(&json!(1e-6))
    );
    assert_eq!(catalog.model_count(), 2);
    assert_eq!(
        catalog
            .served_entries()
            .map(|(key, _)| key)
            .collect::<Vec<_>>(),
        ["Real", "After", "real-latest"]
    );
    assert_eq!(
        written(&catalog),
        r#"{"Real":{"litellm_provider":"t","input_cost_per_token":1e-6},"real-latest":{"alias_of":"Real"},"After":{"litellm_provider":"t"}}"#
    );
}

#[rstest]
fn a_dangling_alias_of_row_is_rejected_and_dropped_from_the_written_document() {
    let parsed = loaded(json!({
        "Real": {"litellm_provider": "t"},
        "ghost-latest": {"alias_of": "Ghost"}
    }));
    let (catalog, removed) = parsed.value.without_rejected(&parsed.errors);
    assert_eq!(removed.len(), 1);
    assert!(catalog.lookup("ghost-latest").is_none());
    assert_eq!(written(&catalog), r#"{"Real":{"litellm_provider":"t"}}"#);
}

#[rstest]
fn an_alias_of_row_with_other_fields_is_served_as_its_target_until_its_row_is_rejected() {
    let parsed = loaded(json!({
        "Real": {"litellm_provider": "t", "input_cost_per_token": 1e-6},
        "real-latest": {"alias_of": "Real", "input_cost_per_token": 9e-6}
    }));
    let found = parsed.value.lookup("real-latest").unwrap();
    assert_eq!(found.canonical_key, "Real");
    assert_eq!(
        found.entry.field("input_cost_per_token"),
        Some(&json!(1e-6))
    );
    let (catalog, removed) = parsed.value.without_rejected(&parsed.errors);
    assert_eq!(removed.len(), 1);
    assert!(catalog.lookup("real-latest").is_none());
    assert_eq!(
        written(&catalog),
        r#"{"Real":{"litellm_provider":"t","input_cost_per_token":1e-6}}"#
    );
}

#[rstest]
#[case::utf8_with_a_byte_order_mark([b"\xEF\xBB\xBF".as_slice(), br#"{"m":{"litellm_provider":"p"}}"#].concat())]
#[case::utf16_little_endian(utf16(br#"{"m":{"litellm_provider":"p"}}"#, [0xFF, 0xFE], u16::to_le_bytes))]
#[case::utf16_big_endian(utf16(br#"{"m":{"litellm_provider":"p"}}"#, [0xFE, 0xFF], u16::to_be_bytes))]
fn a_document_that_starts_with_a_byte_order_mark_parses_as_its_text(#[case] body: Vec<u8>) {
    let catalog = Catalog::parse(&body).unwrap().value;
    assert_eq!(catalog.model_names().collect::<Vec<_>>(), ["m"]);
}

#[rstest]
fn a_byte_order_mark_before_bytes_that_are_not_its_encoding_is_invalid_json() {
    let error = Catalog::parse(&[0xFF, 0xFE, b'{', b'}', b'x']).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Json);
}

#[rstest]
fn a_pointer_row_that_repeats_a_listed_alias_is_dropped_and_the_model_is_kept() {
    let parsed = loaded(json!({
        "Real": {"litellm_provider": "t", "aliases": ["real-latest"]},
        "real-latest": {"alias_of": "Real"}
    }));
    let (catalog, removed) = parsed.value.without_rejected(&parsed.errors);
    assert_eq!(removed.len(), 1);
    assert_eq!(catalog.lookup("real-latest").unwrap().canonical_key, "Real");
    assert_eq!(
        written(&catalog),
        r#"{"Real":{"litellm_provider":"t","aliases":["real-latest"]}}"#
    );
}

#[rstest]
fn bundled_model_count_matches_the_parsed_registry() {
    let parsed = Catalog::parse(BUNDLED_REGISTRY).unwrap().value;

    assert_eq!(BUNDLED_MODEL_COUNT, parsed.model_count());
}

#[rstest]
fn the_bundled_catalog_serves_the_registry_like_a_full_parse() {
    let full = Catalog::parse(BUNDLED_REGISTRY).unwrap().value;
    let bundled = Catalog::parse_bundled().unwrap().value;

    assert_eq!(bundled.aliases(), full.aliases());
    assert!(bundled.served_entries().eq(full.served_entries()));
    assert!(
        bundled
            .entries_as_written()
            .map(|(key, _)| key)
            .eq(full.entries_as_written().map(|(key, _)| key))
    );
    assert_eq!(
        bundled.fallback_rules().map(<[_]>::len),
        full.fallback_rules().map(<[_]>::len)
    );
}

#[rstest]
fn the_converse_sampling_flag_is_read_from_its_flat_field() {
    let document = json!({
        "fallback_generalizations": {"rules": [{"name": "family", "pattern": "^new-", "model_info": {}}]},
        "Test": {"litellm_provider": "bedrock_converse", "bedrock_converse_supports_sampling_params": false}
    });
    let problems: Vec<String> = Catalog::problems(document.to_string().as_bytes())
        .iter()
        .map(report)
        .collect();
    assert!(problems.is_empty(), "{problems:#?}");
    let catalog = catalog(document);
    let model = Model::from_fields(catalog.lookup("Test").unwrap().entry.fields()).unwrap();
    assert_eq!(
        model.attributes.bedrock_converse_supports_sampling_params,
        Some(false)
    );
}

#[rstest]
fn the_converse_sampling_flag_inside_bedrock_provider_config_is_refused() {
    let document = json!({
        "fallback_generalizations": {"rules": [{"name": "family", "pattern": "^new-", "model_info": {}}]},
        "Test": {
            "litellm_provider": "bedrock_converse",
            "bedrock_provider_config": {"converse_supports_sampling_params": false}
        }
    });
    let problems: Vec<String> = Catalog::problems(document.to_string().as_bytes())
        .iter()
        .map(report)
        .collect();
    assert_eq!(problems.len(), 1, "{problems:#?}");
    assert!(
        problems[0].contains("unknown field `converse_supports_sampling_params`"),
        "{problems:#?}"
    );
}

#[rstest]
#[case::string(json!("false"))]
#[case::number(json!(0))]
fn a_converse_sampling_flag_that_is_not_a_boolean_is_refused(#[case] value: Value) {
    let document = json!({
        "fallback_generalizations": {"rules": [{"name": "family", "pattern": "^new-", "model_info": {}}]},
        "Test": {"litellm_provider": "bedrock_converse", "bedrock_converse_supports_sampling_params": value}
    });
    let problems: Vec<String> = Catalog::problems(document.to_string().as_bytes())
        .iter()
        .map(report)
        .collect();
    assert_eq!(problems.len(), 1, "{problems:#?}");
    assert!(problems[0].contains("expected a boolean"), "{problems:#?}");
}
