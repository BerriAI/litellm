//! The SystemOne question of the `oss_classifier` (design §8.24.3) and how its answer becomes a
//! tier: the tiers a profile shows are the choices, and an answer that names none of them is no
//! tier at all.

use litellm_domain::smart_routing::complexity::oss::{
    DEFAULT_INSTRUCTIONS, QUESTION, criteria, request_body, tier_of,
};
use litellm_domain::smart_routing::profile::ComplexityCfg;
use serde_json::{Value, json};

fn cfg(extra: Value) -> ComplexityCfg {
    let mut value = json!({"tiers": {
        "SIMPLE": "s", "MEDIUM": "m", "COMPLEX": "c", "REASONING": "r"
    }});
    value
        .as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    serde_json::from_value(value).unwrap()
}

fn answer(choice: &str) -> Value {
    json!({"answers": {QUESTION: {
        "type": "choice", "choice": choice, "confidence": 0.9,
        "probabilities": {choice: 0.9}
    }}})
}

#[test]
fn built_in_tiers_are_the_choices_in_ladder_order_with_their_labels() {
    let labels: Vec<String> = criteria(&cfg(json!({"tier_labels": {"SIMPLE": "Easy"}})))
        .into_iter()
        .map(|(label, _)| label)
        .collect();

    assert_eq!(labels, ["Easy", "MEDIUM", "COMPLEX", "REASONING"]);
}

#[test]
fn a_custom_tier_set_is_the_choices_with_its_own_descriptions() {
    let choices = criteria(&cfg(json!({"tier_definitions": [
        {"name": "TRIAGE", "description": "route it to a person"},
        {"name": "SIMPLE"},
        {"name": "REASONING"}
    ]})));

    assert_eq!(
        choices[0],
        ("TRIAGE".to_owned(), "route it to a person".to_owned())
    );
    assert_eq!(choices[1].0, "SIMPLE");
    assert!(
        choices[1].1.contains("Greetings"),
        "a built-in name without text keeps its own criteria: {choices:?}"
    );
    assert_eq!(choices[2].0, "REASONING");
}

#[test]
fn the_request_is_one_choice_question_named_tier_over_the_state() {
    let body = request_body(
        "the state",
        DEFAULT_INSTRUCTIONS,
        &[("SIMPLE".to_owned(), "easy".to_owned())],
    );

    assert_eq!(body["state"], "the state");
    let question = &body["questions"][QUESTION];
    assert_eq!(question["type"], "choice");
    assert_eq!(question["instructions"], DEFAULT_INSTRUCTIONS);
    assert_eq!(question["criteria"]["SIMPLE"], "easy");
    assert_eq!(
        body.len(),
        2,
        "nothing else of the caller reaches the provider"
    );
}

#[test]
fn an_answer_naming_a_shown_label_resolves_to_its_canonical_tier() {
    let config = cfg(json!({"tier_labels": {"COMPLEX": "Hard"}}));

    assert_eq!(
        tier_of(&answer("Hard"), &config).as_deref(),
        Some("COMPLEX")
    );
    assert_eq!(
        tier_of(&answer(" simple "), &config).as_deref(),
        Some("SIMPLE")
    );
}

#[test]
fn an_answer_that_names_no_tier_or_is_not_a_choice_is_no_tier() {
    let config = cfg(json!({}));
    let score = json!({"answers": {QUESTION: {
        "type": "score", "score": 1.0, "confidence": 0.5, "legend": {}, "probabilities": {}
    }}});

    assert_eq!(tier_of(&answer("ENORMOUS"), &config), None);
    assert_eq!(tier_of(&score, &config), None);
    assert_eq!(tier_of(&json!({"answers": {}}), &config), None);
    assert_eq!(tier_of(&json!({"tier": "SIMPLE"}), &config), None);
}
