//! The Decisions IR, the SystemOne and OpenAI Decisions formats, their bridges and the extraction
//! request (plan P9 Task 14, design §8.23.3). The golden fixtures name the reference source lines
//! they were derived from in their first line.

use std::collections::BTreeSet;

use litellm_domain::decisions::bridge;
use litellm_domain::decisions::extraction::{self, DropPolicy, ExtractionImage, FieldKind};
use litellm_domain::decisions::ir::{
    Asset, Input, IrQuestion, IrRequest, Media, images_as_assets, systemone_keys, text,
};
use litellm_domain::decisions::{DecisionsError, openai, systemone};
use serde_json::{Value, json};

macro_rules! fixture {
    ($name:literal) => {
        include_str!(concat!(
            "../../../../crates/domain/data/decisions_golden/",
            $name,
            ".json"
        ))
    };
}

fn golden(text: &str) -> Value {
    let (first, rest) = text.split_once('\n').unwrap();
    assert!(
        first.starts_with("// ref: litellm/") && first.contains(".py:"),
        "a fixture names its reference source in the first line: {first}"
    );
    serde_json::from_str(rest).unwrap()
}

fn media_view(media: &Media) -> Value {
    match media {
        Media::Url(url) => json!(url),
        Media::Base64 {
            content_type,
            base64,
        } => json!({ "content_type": content_type, "base64": base64 }),
    }
}

fn question_view(question: &IrQuestion) -> Value {
    match question {
        IrQuestion::Predicate {
            name,
            instructions,
            criteria,
        } => json!({
            "kind": "predicate",
            "name": name,
            "instructions": instructions,
            "criteria": criteria.as_ref().map(|c| {
                c.0.iter().map(|(flag, rule)| json!([flag, rule])).collect::<Vec<_>>()
            }),
        }),
        IrQuestion::Choice {
            name,
            instructions,
            choices,
        } => json!({
            "kind": "choice",
            "name": name,
            "instructions": instructions,
            "choices": choices.iter().map(|option| {
                json!({ "value": option.value.to_json(), "description": option.description })
            }).collect::<Vec<_>>(),
        }),
        IrQuestion::Score {
            name,
            instructions,
            levels,
        } => json!({
            "kind": "score",
            "name": name,
            "instructions": instructions,
            "levels": levels.iter().map(|level| {
                json!({ "label": level.label, "description": level.description })
            }).collect::<Vec<_>>(),
        }),
        IrQuestion::Box { name, instructions } => json!({
            "kind": "box",
            "name": name,
            "instructions": instructions,
        }),
    }
}

fn ir_view(request: &IrRequest) -> Value {
    let (state, images) = match &request.input {
        Input::State { state, images } => (
            state.clone(),
            images.iter().map(media_view).collect::<Vec<_>>(),
        ),
        Input::Messages(_) => panic!("a SystemOne request has a state"),
    };
    json!({
        "state": state,
        "images": images,
        "questions": request.questions.iter().map(question_view).collect::<Vec<_>>(),
    })
}

fn parse_systemone(body: &Value) -> IrRequest {
    systemone::to_ir(&systemone::parse(body).unwrap())
}

fn parse_openai(body: &Value) -> IrRequest {
    openai::to_ir(&openai::parse(body).unwrap())
}

#[test]
fn systemone_to_ir_golden_per_question_kind() {
    for text in [
        fixture!("systemone_to_ir_noul"),
        fixture!("systemone_to_ir_choice"),
        fixture!("systemone_to_ir_score"),
        fixture!("systemone_to_ir_box"),
    ] {
        let case = golden(text);
        assert_eq!(ir_view(&parse_systemone(&case["input"])), case["expected"]);
    }
}

#[test]
fn ir_to_openai_golden_per_question_kind() {
    for text in [
        fixture!("ir_to_openai_predicate"),
        fixture!("ir_to_openai_choice"),
        fixture!("ir_to_openai_score"),
        fixture!("ir_to_openai_box"),
        fixture!("ir_to_openai_state_json_text"),
        fixture!("ir_to_openai_choice_bool_and_level_description"),
    ] {
        let case = golden(text);
        let ir = match case["from"].as_str().unwrap() {
            "systemone" => parse_systemone(&case["input"]),
            "openai" => parse_openai(&case["input"]),
            other => panic!("unknown source format {other}"),
        };
        assert_eq!(openai::from_ir("gpt-x", &ir).unwrap(), case["expected"]);
    }
}

fn caller_openai_request(named: bool) -> Value {
    let name = |name: &str| if named { json!(name) } else { Value::Null };
    let mut questions = vec![
        json!({"type": "predicate", "instructions": "Urgent?"}),
        json!({"type": "choice", "instructions": "Fine?",
               "choices": [{"value": true}, {"value": false}]}),
        json!({"type": "score", "instructions": "How good?",
               "levels": [{"label": "low"}, {"label": "high"}]}),
    ];
    for (question, label) in questions.iter_mut().zip(["z-q", "a-q", "m-q"]) {
        if let (Some(map), false) = (question.as_object_mut(), name(label).is_null()) {
            map.insert("name".into(), name(label));
        }
    }
    json!({"input": "ticket", "questions": questions})
}

#[test]
fn openai_to_ir_to_systemone_roundtrip_preserves_caller_keys_and_order() {
    let request = openai::parse(&caller_openai_request(true)).unwrap();
    let provider_body = bridge::decisions_to_systemone("m", &request);
    let questions = provider_body["questions"].as_object().unwrap();
    assert_eq!(
        questions.keys().cloned().collect::<BTreeSet<_>>(),
        BTreeSet::from(["z-q".to_owned(), "a-q".to_owned(), "m-q".to_owned()])
    );
    assert_eq!(questions["z-q"]["type"], "noul");
    assert_eq!(
        questions["a-q"]["criteria"],
        json!({"true": null, "false": null})
    );
    assert_eq!(questions["m-q"]["criteria"], json!(["low", "high"]));

    let provider_response = systemone::parse_response(&json!({
        "model": "provider-model",
        "answers": {
            "m-q": {"type": "score", "score": 1.0, "confidence": 0.8,
                    "legend": ["low", "high"], "probabilities": {"0": 0.2, "1": 0.8}},
            "z-q": {"type": "noul", "noul": 0.7},
            "a-q": {"type": "choice", "choice": "true", "confidence": 0.9,
                    "probabilities": {"true": 0.9, "false": 0.1}},
        },
        "usage": {"input_tokens": 10, "output_tokens": 3, "cached_tokens": 4},
    }))
    .unwrap();
    let caller =
        bridge::systemone_answers_to_decisions(&provider_response, &request, "caller-model")
            .unwrap()
            .to_json();
    let answers = caller["answers"].as_array().unwrap();
    let order: Vec<(&str, &str)> = answers
        .iter()
        .map(|a| (a["name"].as_str().unwrap(), a["type"].as_str().unwrap()))
        .collect();
    assert_eq!(
        order,
        vec![("z-q", "predicate"), ("a-q", "choice"), ("m-q", "score")]
    );
    assert_eq!(answers[1]["choice"], json!(true));
    assert_eq!(
        answers[1]["probabilities"],
        json!([
            {"value": true, "probability": 0.9},
            {"value": false, "probability": 0.1}
        ])
    );
    assert_eq!(caller["model"], "provider-model");
    assert_eq!(caller["usage"]["total_tokens"], 13);
    assert_eq!(caller["usage"]["input_tokens_details"]["cached_tokens"], 4);
}

#[test]
fn unnamed_questions_are_keyed_by_position() {
    let request = openai::parse(&caller_openai_request(false)).unwrap();
    let provider_body = bridge::decisions_to_systemone("m", &request);
    let keys: Vec<_> = provider_body["questions"]
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .collect();
    assert_eq!(
        keys.iter().cloned().collect::<BTreeSet<_>>(),
        BTreeSet::from(["0".to_owned(), "1".to_owned(), "2".to_owned()])
    );
    assert_eq!(
        systemone_keys(&openai::to_ir(&request).questions),
        vec!["0", "1", "2"]
    );
}

#[test]
fn duplicate_or_partial_names_fall_back_to_positions() {
    let request = openai::parse(&json!({
        "input": "t",
        "questions": [
            {"type": "predicate", "name": "a", "instructions": "x"},
            {"type": "predicate", "name": "a", "instructions": "y"},
        ]
    }))
    .unwrap();
    assert_eq!(
        systemone_keys(&openai::to_ir(&request).questions),
        vec!["0", "1"]
    );
    let partial = openai::parse(&json!({
        "input": "t",
        "questions": [
            {"type": "predicate", "name": "a", "instructions": "x"},
            {"type": "predicate", "instructions": "y"},
        ]
    }))
    .unwrap();
    assert_eq!(
        systemone_keys(&openai::to_ir(&partial).questions),
        vec!["0", "1"]
    );
}

fn openai_with_questions(count: usize) -> Value {
    let questions: Vec<Value> = (0..count)
        .map(|_| json!({"type": "predicate", "instructions": "ok?"}))
        .collect();
    json!({"input": "t", "questions": questions})
}

#[test]
fn question_count_bounds_1_to_128() {
    assert!(openai::parse(&openai_with_questions(0)).is_err());
    assert!(openai::parse(&openai_with_questions(1)).is_ok());
    assert!(openai::parse(&openai_with_questions(128)).is_ok());
    assert!(openai::parse(&openai_with_questions(129)).is_err());
    assert!(systemone::parse(&json!({"state": "t", "questions": {}})).is_err());
    assert!(
        systemone::parse(
            &json!({"state": "t", "questions": {"": {"type": "box", "instructions": "x"}}})
        )
        .is_err()
    );
}

#[test]
fn choice_and_score_option_bounds() {
    let choices = |count: usize| {
        let items: Vec<Value> = (0..count)
            .map(|i| json!({"value": format!("v{i}")}))
            .collect();
        json!({"input": "t", "questions": [{"type": "choice", "instructions": "x", "choices": items}]})
    };
    assert!(openai::parse(&choices(1)).is_err());
    assert!(openai::parse(&choices(2)).is_ok());
    assert!(openai::parse(&choices(255)).is_ok());
    assert!(openai::parse(&choices(256)).is_err());
    let levels = |count: usize| {
        let items: Vec<Value> = (0..count)
            .map(|i| json!({"label": format!("l{i}")}))
            .collect();
        json!({"input": "t", "questions": [{"type": "score", "instructions": "x", "levels": items}]})
    };
    assert!(openai::parse(&levels(1)).is_err());
    assert!(openai::parse(&levels(10)).is_ok());
    assert!(openai::parse(&levels(11)).is_err());
    let score = |count: usize| {
        let items: Vec<Value> = (0..count).map(|i| json!(format!("l{i}"))).collect();
        json!({"state": "t", "questions": {"q": {"type": "score", "criteria": items}}})
    };
    assert!(systemone::parse(&score(0)).is_err());
    assert!(systemone::parse(&score(1)).is_ok());
    assert!(systemone::parse(&score(10)).is_ok());
    assert!(systemone::parse(&score(11)).is_err());
}

#[test]
fn boolean_choice_cannot_share_its_text_with_a_string_choice() {
    let body = json!({"input": "t", "questions": [{"type": "choice", "instructions": "x",
        "choices": [{"value": true}, {"value": "true"}]}]});
    assert!(openai::parse(&body).is_err());
    let duplicate = json!({"input": "t", "questions": [{"type": "choice", "instructions": "x",
        "choices": [{"value": "a"}, {"value": "a"}]}]});
    assert!(openai::parse(&duplicate).is_err());
}

fn extraction_body(extra: Value) -> Value {
    let mut body = json!({"state": "invoice", "fields": {"total": {"type": "number"}}});
    if let (Some(map), Some(extra)) = (body.as_object_mut(), extra.as_object()) {
        map.extend(extra.clone());
    }
    body
}

fn parse_extraction(body: &Value) -> Result<extraction::Parsed, DecisionsError> {
    extraction::parse(body, &DropPolicy::default())
}

const PNG: &str = "data:image/png;base64,iVBORw0KGgo=";

#[test]
fn extraction_accepts_only_data_url_images_and_at_most_4() {
    let one = |image: Value| parse_extraction(&extraction_body(json!({"images": [image]})));
    assert!(one(json!(PNG)).is_ok());
    assert!(one(json!("DATA:image/png;base64,AAAA")).is_ok());
    assert!(one(json!({"content_type": "image/png", "base64": "AAAA"})).is_ok());
    assert!(one(json!("https://example.com/a.png")).is_err());
    assert!(one(json!("http://example.com/a.png")).is_err());
    assert!(one(json!("not a url")).is_err());
    assert!(one(json!(7)).is_err());

    let many =
        |count: usize| parse_extraction(&extraction_body(json!({"images": vec![PNG; count]})));
    let four = many(4).unwrap();
    assert_eq!(four.request.images.len(), 4);
    assert!(matches!(
        four.request.images.first(),
        Some(ExtractionImage::DataUrl(_))
    ));
    assert!(many(5).is_err());
    assert!(many(0).unwrap().request.images.is_empty());
}

#[test]
fn extraction_unknown_top_level_key_is_error_unless_drop_params() {
    let body = extraction_body(json!({"unknown_key": 1, "model": "m"}));
    assert_eq!(
        parse_extraction(&body).unwrap_err(),
        DecisionsError::UnknownKey {
            key: "unknown_key".into()
        }
    );
    let dropping = DropPolicy {
        drop_params: true,
        ..DropPolicy::default()
    };
    let parsed = extraction::parse(&body, &dropping).unwrap();
    assert_eq!(parsed.dropped, vec!["unknown_key".to_owned()]);
    assert_eq!(parsed.request.state, "invoice");

    let only_that_key = DropPolicy {
        additional: BTreeSet::from(["unknown_key".to_owned()]),
        ..DropPolicy::default()
    };
    assert!(extraction::parse(&body, &only_that_key).is_ok());
    let other_key = DropPolicy {
        additional: BTreeSet::from(["another".to_owned()]),
        ..DropPolicy::default()
    };
    assert!(extraction::parse(&body, &other_key).is_err());

    assert!(parse_extraction(&extraction_body(json!({"unset": null, "off": false}))).is_ok());
    assert!(parse_extraction(&extraction_body(json!({"on": true}))).is_err());
}

#[test]
fn extraction_fields_are_typed_and_named() {
    let kinds = [
        "text", "number", "date", "time", "datetime", "duration", "estimate", "forecast",
    ];
    for kind in kinds {
        let body = json!({"state": "s", "fields": {"f": {"type": kind}}});
        let parsed = parse_extraction(&body).unwrap();
        assert_eq!(parsed.request.fields.first().unwrap().1.kind.name(), kind);
    }
    let list = json!({"state": "s", "fields": {"f": {"type": "list", "items": "number"}}});
    assert_eq!(
        parse_extraction(&list)
            .unwrap()
            .request
            .fields
            .first()
            .unwrap()
            .1
            .kind,
        FieldKind::List
    );
    for bad in [
        json!({"state": "s", "fields": {"f": {"type": "list"}}}),
        json!({"state": "s", "fields": {"f": {"type": "colour"}}}),
        json!({"state": "s", "fields": {}}),
        json!({"state": "s", "fields": {"1st": {"type": "text"}}}),
        json!({"state": "s", "fields": {"has space": {"type": "text"}}}),
        json!({"state": "s", "fields": {"f": {"type": "number", "integer": "yes"}}}),
        json!({"state": "s", "fields": {"f": {"type": "estimate", "scale": "cubic"}}}),
        json!({"state": "s"}),
    ] {
        assert!(parse_extraction(&bad).is_err(), "{bad}");
    }
    let long_name = "a".repeat(64);
    let too_long = "a".repeat(65);
    assert!(parse_extraction(&json!({"fields": {long_name: {"type": "text"}}})).is_ok());
    assert!(parse_extraction(&json!({"fields": {too_long: {"type": "text"}}})).is_err());
    // User ruling 122: a nested key the format does not define is refused, never sent on.
    for bad in [
        json!({"fields": {"f": {"type": "text", "vendor_hint": 3}}}),
        json!({"fields": {"f": {"type": "text"}}, "options": {"vendor_hint": 3}}),
        json!({"fields": {"f": {"type": "text"}},
            "images": [{"content_type": "image/png", "base64": "AA", "vendor_hint": 3}]}),
    ] {
        assert!(parse_extraction(&bad).is_err(), "{bad}");
    }
}

fn systemone_caller(questions: Value) -> systemone::SystemOneRequest {
    systemone::parse(&json!({"state": "ticket", "questions": questions})).unwrap()
}

#[test]
fn refusal_maps_in_both_directions() {
    let caller = openai::parse(&json!({
        "input": "t",
        "questions": [
            {"type": "predicate", "name": "a", "instructions": "x"},
            {"type": "predicate", "name": "b", "instructions": "y"},
        ]
    }))
    .unwrap();
    let provider = systemone::parse_response(&json!({
        "answers": {"a": {"type": "noul", "noul": 0.5}}
    }))
    .unwrap();
    let out = bridge::systemone_answers_to_decisions(&provider, &caller, "m")
        .unwrap()
        .to_json();
    assert_eq!(out["answers"][0]["type"], "predicate");
    assert_eq!(out["answers"][1], json!({"type": "refusal", "name": "b"}));

    let caller = systemone_caller(json!({
        "a": {"type": "noul", "instructions": "x"},
        "b": {"type": "noul", "instructions": "y"},
    }));
    let provider = openai::parse_response(&json!({
        "model": "m",
        "answers": [
            {"type": "refusal", "name": "a"},
            {"type": "predicate", "name": "b", "probability": 0.25},
        ],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }))
    .unwrap();
    let out = bridge::decisions_answers_to_systemone(&provider, &caller)
        .unwrap()
        .to_json();
    assert_eq!(out["answers"], json!({"b": {"type": "noul", "noul": 0.25}}));
}

#[test]
fn an_answer_of_another_kind_is_a_refusal() {
    let caller = openai::parse(&json!({
        "input": "t",
        "questions": [{"type": "box", "name": "a", "instructions": "x"}]
    }))
    .unwrap();
    let provider = systemone::parse_response(&json!({
        "answers": {"a": {"type": "noul", "noul": 0.5}}
    }))
    .unwrap();
    let out = bridge::systemone_answers_to_decisions(&provider, &caller, "m")
        .unwrap()
        .to_json();
    assert_eq!(out["answers"][0], json!({"type": "refusal", "name": "a"}));
}

#[test]
fn box_question_geometry_is_preserved() {
    let geometry = json!({"top": 0.1, "bottom": 0.9, "left": 0.2, "right": 0.8, "label": "mug"});
    let caller = openai::parse(&json!({
        "input": "t",
        "questions": [{"type": "box", "name": "mug", "instructions": "the mug"}]
    }))
    .unwrap();
    let provider = systemone::parse_response(&json!({
        "answers": {"mug": {"type": "box", "box": geometry, "confidence": null}}
    }))
    .unwrap();
    let out = bridge::systemone_answers_to_decisions(&provider, &caller, "m")
        .unwrap()
        .to_json();
    assert_eq!(out["answers"][0]["box"], geometry);
    assert!(out["answers"][0]["confidence"].is_null());

    let caller = systemone_caller(json!({"mug": {"type": "box", "instructions": "the mug"}}));
    let provider = openai::parse_response(&json!({
        "model": "m",
        "answers": [{"type": "box", "name": "mug", "box": geometry, "confidence": 0.75}],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }))
    .unwrap();
    let out = bridge::decisions_answers_to_systemone(&provider, &caller)
        .unwrap()
        .to_json();
    assert_eq!(out["answers"]["mug"]["box"], geometry);
    assert_eq!(out["answers"]["mug"]["confidence"], 0.75);
}

#[test]
fn bridge_never_invents_answers_for_unanswered_questions() {
    let caller = systemone_caller(json!({
        "a": {"type": "noul", "instructions": "x"},
        "b": {"type": "choice", "criteria": {"x": null, "y": null}},
        "c": {"type": "score", "criteria": ["lo", "hi"]},
    }));
    let provider = openai::parse_response(&json!({
        "model": "m",
        "answers": [{"type": "predicate", "name": "a", "probability": 0.5}],
        "usage": {"input_tokens": 2, "output_tokens": 1, "total_tokens": 3},
    }))
    .unwrap();
    let out = bridge::decisions_answers_to_systemone(&provider, &caller)
        .unwrap()
        .to_json();
    assert_eq!(out["answers"], json!({"a": {"type": "noul", "noul": 0.5}}));

    let openai_caller = openai::parse(&json!({
        "input": "t",
        "questions": [
            {"type": "predicate", "name": "a", "instructions": "x"},
            {"type": "predicate", "name": "b", "instructions": "y"},
        ]
    }))
    .unwrap();
    let surplus = openai::parse_response(&json!({
        "model": "m",
        "answers": [
            {"type": "predicate", "name": "a", "probability": 0.5},
            {"type": "predicate", "name": "b", "probability": 0.6},
            {"type": "predicate", "name": "c", "probability": 0.7},
        ],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }))
    .unwrap();
    let ir_request = openai::to_ir(&openai_caller);
    let ir = openai::response_to_ir(&surplus, &ir_request);
    assert_eq!(ir.answers.len(), 2);
}

#[test]
fn answers_and_questions_that_differ_in_length_are_an_error() {
    let request = parse_openai(&json!({
        "input": "t",
        "questions": [{"type": "predicate", "instructions": "x"}]
    }));
    let ir = litellm_domain::decisions::ir::IrResponse {
        model: None,
        answers: Vec::new(),
        usage: None,
        extra: serde_json::Map::new(),
    };
    assert_eq!(
        systemone::response_from_ir(&ir, &request).unwrap_err(),
        DecisionsError::AnswerCount {
            questions: 1,
            answers: 0
        }
    );
    assert!(openai::response_from_ir(&ir, &request, "m").is_err());
}

#[test]
fn score_answer_reads_a_legend_list_and_falls_back_to_the_question_label() {
    let caller = systemone_caller(json!({"q": {"type": "score", "criteria": ["lo", "mid", "hi"]}}));
    let ir_request = systemone::to_ir(&caller);
    let provider = systemone::parse_response(&json!({
        "answers": {"q": {"type": "score", "score": 1.5, "confidence": 0.6,
                          "legend": ["LOW", "MID"], "probabilities": {"0": 0.1, "1": 0.5, "2": 0.4}}}
    }))
    .unwrap();
    let ir = systemone::response_to_ir(&provider, &ir_request);
    let out = systemone::response_from_ir(&ir, &ir_request)
        .unwrap()
        .to_json();
    assert_eq!(
        out["answers"]["q"]["legend"],
        json!({"0": "LOW", "1": "MID", "2": "hi"})
    );
    assert_eq!(ir.answers.len(), 1);
    assert!(
        systemone::parse_response(&json!({"answers": {"q": {"type": "score", "score": 1.0,
            "confidence": 0.5, "legend": [1, 2], "probabilities": {}}}}))
        .is_err()
    );
}

#[test]
fn choice_answer_restores_typed_values_and_keeps_unknown_labels() {
    let caller = openai::parse(&json!({
        "input": "t",
        "questions": [{"type": "choice", "name": "q", "instructions": "x",
                       "choices": [{"value": true}, {"value": false}]}]
    }))
    .unwrap();
    let provider = systemone::parse_response(&json!({
        "answers": {"q": {"type": "choice", "choice": "maybe", "confidence": 0.4,
                          "probabilities": {"true": 0.3, "false": 0.3, "maybe": 0.4}}}
    }))
    .unwrap();
    let out = bridge::systemone_answers_to_decisions(&provider, &caller, "m")
        .unwrap()
        .to_json();
    assert_eq!(out["answers"][0]["choice"], "maybe");
    assert_eq!(
        out["answers"][0]["probabilities"],
        json!([
            {"value": true, "probability": 0.3},
            {"value": false, "probability": 0.3}
        ])
    );
}

#[test]
fn openai_provider_request_refuses_what_it_cannot_carry() {
    let with_audio = parse_openai(&json!({
        "input": "t",
        "audio": ["data:audio/wav;base64,AAAA"],
        "questions": [{"type": "predicate", "instructions": "x"}]
    }));
    let err = openai::from_ir("m", &with_audio).unwrap_err();
    assert_eq!(
        err.reason,
        "audio/video input is not supported by this Decisions provider"
    );

    let caller = systemone_caller(json!({"q": {"type": "choice", "criteria": {"only": null}}}));
    let err = bridge::systemone_to_decisions("m", &caller).unwrap_err();
    assert_eq!(
        err.reason,
        "OpenAI needs at least 2 choices or levels on every choice or score question"
    );
    let single = systemone_caller(json!({"q": {"type": "score", "criteria": ["only"]}}));
    assert!(bridge::systemone_to_decisions("m", &single).is_err());
}

#[test]
fn media_limits_and_forms() {
    let body = |extra: Value| {
        let mut body =
            json!({"state": "t", "questions": {"q": {"type": "box", "instructions": "x"}}});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        body
    };
    let clip = "data:audio/wav;base64,AAAA";
    assert!(systemone::parse(&body(json!({"audio": [clip, clip, clip, clip]}))).is_ok());
    assert!(systemone::parse(&body(json!({"audio": [clip, clip, clip, clip, clip]}))).is_err());
    let video = "data:video/mp4;base64,AAAA";
    assert!(systemone::parse(&body(json!({"videos": [video, video]}))).is_ok());
    assert!(systemone::parse(&body(json!({"videos": [video, video, video]}))).is_err());
    assert!(systemone::parse(&body(json!({"audio": null, "videos": null}))).is_ok());
    assert!(systemone::parse(&body(json!({"audio": ["data:video/mp4;base64,AAAA"]}))).is_err());
    assert!(
        systemone::parse(&body(
            json!({"audio": [{"content_type": "audio/wav", "base64": "AAAA"}]})
        ))
        .is_ok()
    );
    assert!(
        systemone::parse(&body(
            json!({"audio": [{"content_type": "video/mp4", "base64": "AAAA"}]})
        ))
        .is_err()
    );
    assert!(
        systemone::parse(&body(
            json!({"audio": [{"content_type": "audio/wav", "base64": ""}]})
        ))
        .is_err()
    );
    assert!(
        systemone::parse(&body(
            json!({"audio": [{"content_type": "audio/wav", "base64": "A", "x": 1}]})
        ))
        .is_err()
    );

    assert!(systemone::parse(&body(json!({"images": ["https://example.com/a.png"]}))).is_ok());
    assert!(systemone::parse(&body(json!({"images": ["ftp://example.com/a.png"]}))).is_err());
    assert!(systemone::parse(&body(json!({"images": ["data:image/png;base64,"]}))).is_err());
    assert!(
        systemone::parse(&body(
            json!({"images": ["data:image/png;charset=x;base64,AA=="]})
        ))
        .is_ok()
    );
    assert!(systemone::parse(&body(json!({"images": ["data:image/png,AAAA"]}))).is_err());
}

#[test]
fn assets_are_validated_and_forwarded() {
    let body = |assets: Value| {
        json!({"state": "see `logo`", "assets": assets,
               "questions": {"q": {"type": "box", "instructions": "x"}}})
    };
    let ok = systemone::parse(&body(
        json!({"logo": {"format": "png", "data_base64": "iVBOR=="}}),
    ))
    .unwrap();
    let provider = systemone::from_ir("m", &systemone::to_ir(&ok));
    assert_eq!(
        provider["assets"],
        json!({"logo": {"format": "png", "data_base64": "iVBOR=="}})
    );
    assert!(
        systemone::parse(&body(
            json!({"logo": {"format": "gif", "data_base64": "AA"}})
        ))
        .is_err()
    );
    assert!(
        systemone::parse(&body(
            json!({"logo": {"format": "png", "data_base64": "data:AA"}})
        ))
        .is_err()
    );
    assert!(
        systemone::parse(&body(json!({"  ": {"format": "png", "data_base64": "AA"}}))).is_err()
    );
    let long = "x".repeat(1025);
    assert!(
        systemone::parse(&body(json!({long: {"format": "png", "data_base64": "AA"}}))).is_err()
    );
    assert!(
        systemone::parse(&body(
            json!({"logo": {"type": "image", "format": "jpeg", "data_base64": "AA"}})
        ))
        .is_ok()
    );
    assert!(
        systemone::parse(&body(
            json!({"logo": {"type": "pdf", "format": "png", "data_base64": "AA"}})
        ))
        .is_err()
    );
}

#[test]
fn a_noul_question_needs_instructions_or_criteria() {
    let body = |question: Value| json!({"state": "t", "questions": {"q": question}});
    assert!(systemone::parse(&body(json!({"type": "noul"}))).is_err());
    assert!(systemone::parse(&body(json!({"type": "noul", "criteria": {"true": "x"}}))).is_ok());
    assert!(systemone::parse(&body(json!({"type": "noul", "instructions": "x"}))).is_ok());
    assert!(systemone::parse(&body(json!({"type": "noul", "criteria": {"maybe": "x"}}))).is_err());
    assert!(systemone::parse(&body(json!({"type": "noul", "instructions": 5}))).is_err());
    assert!(systemone::parse(&body(json!({"type": "essay", "instructions": "x"}))).is_err());
    assert!(systemone::parse(&body(json!({"type": "box"}))).is_err());
    assert!(systemone::parse(&body(json!({"type": "choice", "criteria": {}}))).is_err());
}

#[test]
fn openai_messages_carry_text_and_images_to_a_systemone_provider() {
    let caller = openai::parse(&json!({
        "input": [
            {"content": "first"},
            {"role": "user", "type": "message", "content": [
                {"type": "input_image", "image_url": PNG},
                {"type": "input_text", "text": "second"},
                {"type": "input_text", "text": "third"},
            ]},
            {"content": [{"type": "input_image", "image_url": "https://example.com/x.png"}]},
        ],
        "questions": [{"type": "predicate", "name": "a", "instructions": "x"}]
    }))
    .unwrap();
    let body = bridge::decisions_to_systemone("m", &caller);
    assert_eq!(body["state"], "first\n\nsecond\n\nthird");
    assert_eq!(body["images"], json!([PNG, "https://example.com/x.png"]));
    assert!(
        openai::parse(&json!({"input": [{"role": "assistant", "content": "x"}],
            "questions": [{"type": "predicate", "instructions": "x"}]}))
        .is_err()
    );
    assert!(
        openai::parse(&json!({"input": "t",
            "questions": [{"type": "predicate", "instructions": "x", "bogus": 1}]}))
        .is_err()
    );
}

#[test]
fn systemone_images_are_normalised_for_a_systemone_provider() {
    let caller = systemone::parse(&json!({
        "state": "t",
        "images": [
            "DATA:IMAGE/PNG;charset=utf-8;base64,AAAA",
            {"content_type": "image/JPEG;q=1", "base64": "BBBB"},
            "https://example.com/c.png",
        ],
        "questions": {"q": {"type": "box", "instructions": "x"}}
    }))
    .unwrap();
    let body = systemone::from_ir("m", &systemone::to_ir(&caller));
    assert_eq!(
        body["images"],
        json!([
            "data:image/png;base64,AAAA",
            {"content_type": "image/jpeg", "base64": "BBBB"},
            "https://example.com/c.png"
        ])
    );
}

#[test]
fn level_descriptions_travel_to_a_systemone_provider() {
    let caller = openai::parse(&json!({
        "input": "t",
        "questions": [{"type": "score", "name": "q", "instructions": "x",
                       "levels": [{"label": "low", "description": "bad"}, {"label": "high"}]}]
    }))
    .unwrap();
    let body = bridge::decisions_to_systemone("m", &caller);
    assert_eq!(
        body["questions"]["q"]["criteria"],
        json!(["low: bad", "high"])
    );
}

/// User ruling 122 (ruling 136 removed the request-side question extras): a question key the
/// format does not define is refused, and the provider body carries only the format's keys.
#[test]
fn systemone_question_unknown_key_is_refused_and_the_body_names_only_format_keys() {
    let refused = systemone::parse(
        &json!({"state": "ticket", "questions": {"q": {"type": "noul", "instructions": "x", "hint": [1, 2]}}}),
    );
    assert!(refused.is_err());
    let caller = systemone_caller(json!({"q": {"type": "noul", "instructions": "x"}}));
    let body = systemone::from_ir("m", &systemone::to_ir(&caller));
    assert_eq!(
        body["questions"]["q"],
        json!({"type": "noul", "instructions": "x"})
    );
    assert_eq!(body["model"], "m");
}

#[test]
fn text_uses_pythons_json_dumps_form() {
    assert_eq!(text(&json!("plain")), "plain");
    assert_eq!(
        text(&json!({"a": [1, 2.5, true, null], "b": "q\"\n\u{1}\u{1F600}"})),
        "{\"a\": [1, 2.5, true, null], \"b\": \"q\\\"\\n\\u0001\\ud83d\\ude00\"}"
    );
    assert_eq!(text(&json!([])), "[]");
    assert_eq!(text(&json!({})), "{}");
}

#[test]
fn provider_responses_must_have_the_required_fields() {
    assert!(systemone::parse_response(&json!({})).is_err());
    assert!(systemone::parse_response(&json!({"answers": {"q": {"type": "noul"}}})).is_err());
    assert!(systemone::parse_response(&json!({"answers": {"q": {"type": "weird"}}})).is_err());
    assert!(
        systemone::parse_response(&json!({"answers": {"q": {"type": "box",
            "box": {"top": 0, "bottom": 1, "left": 0, "right": 1}}}}))
        .is_err()
    );
    assert!(openai::parse_response(&json!({"model": "m", "answers": []})).is_err());
    assert!(
        openai::parse_response(&json!({"model": "m", "usage": {"input_tokens": 1,
            "output_tokens": 1, "total_tokens": 2},
            "answers": [{"type": "predicate", "probability": 0.5}]}))
        .is_err()
    );
    let usage_extras = systemone::parse_response(&json!({
        "answers": {}, "usage": {"input_tokens": 1, "reasoning_cost": 9}, "trace_id": "t"
    }))
    .unwrap();
    let json = usage_extras.to_json();
    assert_eq!(
        json["usage"],
        json!({"input_tokens": 1, "output_tokens": 0, "reasoning_cost": 9})
    );
    assert_eq!(json["trace_id"], "t");
}

#[test]
fn an_extraction_request_is_written_out_as_it_was_read() {
    let body = extraction_body(json!({
        "fields": {
            "amount": { "type": "number", "unit": "USD", "decimals": 2, "integer": false, "min": 0, "vendor_key": 1 },
            "kinds": { "type": "list", "items": "text", "instructions": "all kinds" },
            "next": { "type": "forecast", "horizon": 3, "interval": "month", "scale": "log", "null_threshold": 0.5 },
        },
        "images": ["data:image/png;base64,AAAA", { "content_type": "image/png", "base64": "BBBB", "note": "x" }],
        "reference_date": "2026-11-24",
        "options": { "include_quantiles": true, "return_state_text": false, "vendor_option": 7 },
    }));
    let request = parse_extraction(&body).unwrap().request;
    let written = extraction::to_json("served-as", &request);
    assert_eq!(written["model"], "served-as");
    for key in ["state", "fields", "images", "reference_date", "options"] {
        assert_eq!(written[key], body[key], "{key}");
    }
    assert_eq!(
        parse_extraction(&written).unwrap().request,
        request,
        "what is written reads back as the same request"
    );
}

#[test]
fn an_extraction_request_leaves_out_what_the_caller_did_not_set() {
    let body = json!({ "fields": { "a": { "type": "text" } } });
    let request = parse_extraction(&body).unwrap().request;
    assert_eq!(
        extraction::to_json("m", &request),
        json!({ "model": "m", "fields": { "a": { "type": "text" } } })
    );
}

#[test]
fn the_extraction_output_bound_grows_with_the_fields_and_most_for_lists_and_forecasts() {
    let bound = |fields: Value| {
        parse_extraction(&json!({ "fields": fields }))
            .unwrap()
            .request
            .output_token_bound()
    };
    let one = bound(json!({ "a": { "type": "text" } }));
    let two = bound(json!({ "a": { "type": "text" }, "b": { "type": "number" } }));
    let listed = bound(json!({ "a": { "type": "list", "items": "text" } }));
    let forecast = bound(json!({ "a": { "type": "forecast" } }));
    assert!(one > 0 && two == one * 2);
    assert!(listed > two && forecast > two);
}

fn messages_ir(content: Value) -> IrRequest {
    openai::to_ir(
        &openai::parse(&json!({
            "input": [{ "role": "user", "type": "message", "content": content }],
            "questions": [{ "type": "predicate", "instructions": "Urgent?" }],
        }))
        .unwrap(),
    )
}

#[test]
fn images_as_assets_leaves_a_state_input_alone_and_names_equal_images_by_one_reference() {
    let state = systemone::to_ir(
        &systemone::parse(
            &json!({ "state": "s", "questions": { "q": { "type": "noul", "instructions": "x" } } }),
        )
        .unwrap(),
    );
    assert_eq!(images_as_assets(state.clone()), state);
    let png = "data:image/png;base64,AAAA";
    let moved = images_as_assets(messages_ir(json!([
        { "type": "input_image", "image_url": png },
        { "type": "input_image", "image_url": png },
        { "type": "input_text", "text": "t" },
    ])));
    assert_eq!(moved.assets.len(), 1, "the same image is one asset");
    let reference = moved.assets.keys().next().unwrap();
    assert_eq!(
        moved.input.state(),
        json!(format!("{reference}\n\n{reference}\n\nt"))
    );
    assert!(moved.input.images().is_empty());
}

#[test]
fn images_as_assets_keeps_existing_assets_and_other_media_types_as_text() {
    let mut request = messages_ir(json!([
        { "type": "input_image", "image_url": "https://example.com/a.jpg" },
        { "type": "input_image", "image_url": "data:image/jpeg;base64,/9j_" },
    ]));
    request.assets.insert(
        "mine".to_owned(),
        Asset {
            typed: false,
            format: "png".to_owned(),
            data_base64: "AAAA".to_owned(),
        },
    );
    let moved = images_as_assets(request);
    assert!(moved.assets.contains_key("mine"));
    assert_eq!(moved.assets.len(), 2);
    let jpeg = moved
        .assets
        .values()
        .find(|asset| asset.format == "jpg")
        .unwrap();
    assert_eq!(jpeg.data_base64, "/9j/");
    assert!(
        moved
            .input
            .state()
            .as_str()
            .unwrap()
            .starts_with("https://example.com/a.jpg\n\n")
    );
}
