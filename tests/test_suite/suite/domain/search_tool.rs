//! Search tool names, settings and the layered allowlist (plan P9 Task 32, design §8.23.9).

use litellm_domain::platform::search::{
    ParamsInvalid, SearchToolAllowance, valid_name, valid_provider, validate_params,
};
use serde_json::{Map, Value, json};

fn params(value: Value) -> Map<String, Value> {
    match value {
        Value::Object(map) => map,
        other => panic!("not an object: {other}"),
    }
}

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|name| (*name).to_owned()).collect()
}

#[test]
fn names_are_url_safe_and_bounded() {
    assert!(valid_name("perplexity-search"));
    assert!(valid_name("my.tool_2"));
    for bad in ["", "a/b", "a b", "tool?x=1", "caf\u{e9}", &"a".repeat(65)] {
        assert!(!valid_name(bad), "{bad:?}");
    }
    assert!(valid_provider("brave"));
    assert!(valid_provider("google_pse"));
    for bad in ["", "Brave", "a/b", "a b"] {
        assert!(!valid_provider(bad), "{bad:?}");
    }
}

#[test]
fn a_key_that_names_a_secret_is_refused_at_any_depth() {
    for bad in [
        json!({"api_key": "x"}),
        json!({"Authorization": "Bearer x"}),
        json!({"search": {"client_secret": "x"}}),
        json!({"list": [{"nested": {"access_token": "x"}}]}),
        json!({"password": "x"}),
    ] {
        let reason = validate_params(&params(bad.clone())).unwrap_err();
        assert!(matches!(reason, ParamsInvalid::SecretKey(_)), "{bad}");
    }
    assert!(validate_params(&params(json!({"country": "us", "max_results": 5}))).is_ok());
}

#[test]
fn api_base_must_be_a_plain_https_url() {
    assert!(
        validate_params(&params(
            json!({"api_base": "https://search.example.com/v1"})
        ))
        .is_ok()
    );
    for bad in [
        json!({"api_base": "http://search.example.com"}),
        json!({"api_base": "https://user:pass@search.example.com"}),
        json!({"api_base": "https://search.example.com/?token=abc"}),
        json!({"api_base": "https://search.example.com/#frag"}),
        json!({"api_base": "not a url"}),
        json!({"api_base": 5}),
    ] {
        assert_eq!(
            validate_params(&params(bad.clone())),
            Err(ParamsInvalid::ApiBase),
            "{bad}"
        );
    }
}

#[test]
fn settings_are_bounded_in_depth_and_size() {
    let deep = (0..12).fold(json!({"leaf": 1}), |inner, _| json!({"n": inner}));
    assert_eq!(validate_params(&params(deep)), Err(ParamsInvalid::TooDeep));
    let nested_ok = (0..4).fold(json!({"leaf": 1}), |inner, _| json!({"n": inner}));
    assert!(validate_params(&params(nested_ok)).is_ok());
    let big = json!({"note": "x".repeat(20_000)});
    assert_eq!(validate_params(&params(big)), Err(ParamsInvalid::TooLarge));
}

#[test]
fn listed_layers_intersect() {
    let allowance = SearchToolAllowance::from_layers(
        [
            names(&["web", "news"]),
            names(&["web", "images"]),
            names(&["web"]),
        ],
        false,
    );
    assert!(allowance.permits("web"));
    assert!(!allowance.permits("news"));
    assert!(!allowance.permits("images"));
    assert!(!allowance.permits("unlisted"));
}

#[test]
fn an_unlisted_layer_does_not_restrict_unless_the_organization_denies_by_default() {
    let open = SearchToolAllowance::from_layers([names(&[]), names(&["web"]), names(&[])], false);
    assert!(open.permits("web"));
    assert!(!open.permits("news"), "a listed layer still restricts");
    let nothing_listed = SearchToolAllowance::from_layers([names(&[]), names(&[])], false);
    assert!(nothing_listed.permits("anything"));
    assert!(SearchToolAllowance::from_layers(Vec::<Vec<String>>::new(), false).permits("any"));

    let strict = SearchToolAllowance::from_layers([names(&[]), names(&["web"])], true);
    assert!(
        !strict.permits("web"),
        "deny by default needs every layer to list the tool"
    );
    let all_listed =
        SearchToolAllowance::from_layers([names(&["web"]), names(&["web", "news"])], true);
    assert!(all_listed.permits("web"));
    assert!(!all_listed.permits("news"));
}

#[test]
fn a_caller_with_no_layers_is_refused_under_deny_by_default_and_by_deny_all() {
    assert!(!SearchToolAllowance::from_layers(Vec::<Vec<String>>::new(), true).permits("web"));
    assert!(!SearchToolAllowance::deny_all().permits("web"));
}
