use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{Direction, GuardrailInput, TextPath, TextRef};
use litellm_domain::guardrails::verdict::{BlockPresentation, BlockStatus, Verdict};
use litellm_domain::ids::ModelGroupId;
use litellm_infra_guardrails_core::envelope::{Action, MAX_REASON_CHARS, parse};
use serde_json::{Value, json};
use ulid::Ulid;

fn input(texts: &[&str]) -> GuardrailInput {
    GuardrailInput {
        direction: Direction::Request,
        texts: texts
            .iter()
            .enumerate()
            .map(|(i, text)| TextRef {
                path: TextPath::new(format!("/t/{i}")),
                text: (*text).to_owned(),
            })
            .collect(),
        images: Vec::new(),
        unscannable: Vec::new(),
        tools: Vec::new(),
        tool_calls: Vec::new(),
        structured_messages: None,
        mcp: None,
        model: ModelGroupId::new(Ulid::from_parts(1, 1)),
        stream_holdback_chars: None,
    }
}

fn verdict(body: Value, texts: &[&str]) -> Result<Verdict, DriverFailure> {
    parse(&body)?.into_verdict("vendor", &input(texts))
}

#[test]
fn only_the_three_documented_words_parse() {
    assert_eq!(
        parse(&json!({"action": "NONE"})).unwrap().action,
        Action::None
    );
    assert_eq!(
        parse(&json!({"action": "BLOCKED"})).unwrap().action,
        Action::Blocked
    );
    assert_eq!(
        parse(&json!({"action": "GUARDRAIL_INTERVENED"}))
            .unwrap()
            .action,
        Action::Intervened
    );
    for bad in [
        json!({"action": "none"}),
        json!({"action": "ALLOW"}),
        json!({"action": ""}),
        json!({"action": 1}),
        json!({"action": null}),
        json!({}),
        json!(null),
        json!("NONE"),
    ] {
        assert_eq!(parse(&bad), Err(DriverFailure::Error), "{bad}");
    }
}

#[test]
fn none_allows_and_blocked_blocks_with_a_400_by_default() {
    assert_eq!(
        verdict(json!({"action": "NONE", "texts": ["ignored"]}), &["a"]),
        Ok(Verdict::Allow)
    );
    let Ok(Verdict::Block(blocked)) = verdict(json!({"action": "BLOCKED"}), &["a"]) else {
        panic!("expected a block");
    };
    assert_eq!(blocked.guardrail, "vendor");
    assert_eq!(
        blocked.presentation,
        BlockPresentation::Error {
            status: BlockStatus::BadRequest
        }
    );
    assert!(!blocked.reason.is_empty());
}

#[test]
fn a_long_reason_is_cut_and_invalid_labels_are_dropped() {
    let long = "r".repeat(MAX_REASON_CHARS * 2);
    let Ok(Verdict::Block(blocked)) = verdict(
        json!({
            "action": "BLOCKED",
            "blocked_reason": long,
            "categories": ["pii", "has@symbol", ""],
            "score": 7.5
        }),
        &["a"],
    ) else {
        panic!("expected a block");
    };
    assert_eq!(blocked.reason.chars().count(), MAX_REASON_CHARS);
    let labels: Vec<&str> = blocked.categories.iter().map(|c| c.as_str()).collect();
    assert_eq!(labels, vec!["pii"]);
    assert!(
        blocked.detection.unwrap().score.is_none(),
        "an out-of-range score is dropped"
    );
}

#[test]
fn an_intervention_edits_only_positions_whose_text_changed() {
    let Ok(Verdict::Modify(edits)) = verdict(
        json!({"action": "GUARDRAIL_INTERVENED", "texts": ["same", "masked"]}),
        &["same", "secret"],
    ) else {
        panic!("expected a modification");
    };
    assert_eq!(edits.texts.len(), 1);
    assert_eq!(edits.texts[0].path, TextPath::new("/t/1"));
    assert_eq!(edits.texts[0].replacement, "masked");
}

#[test]
fn an_intervention_that_changes_nothing_is_a_flag() {
    let result = verdict(
        json!({"action": "GUARDRAIL_INTERVENED", "texts": ["a"], "categories": ["pii"]}),
        &["a"],
    );
    assert!(matches!(result, Ok(Verdict::Flag(_))), "{result:?}");
}

#[test]
fn an_intervention_must_line_up_with_the_input() {
    for texts in [
        json!(null),
        json!(["a", "extra"]),
        json!([]),
        json!("a"),
        json!([1]),
    ] {
        let body = json!({"action": "GUARDRAIL_INTERVENED", "texts": texts});
        assert_eq!(
            verdict(body.clone(), &["a"]),
            Err(DriverFailure::Error),
            "{body}"
        );
    }
}
