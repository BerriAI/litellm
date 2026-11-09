//! The quantity bounds of a batch input file (plan P4 Task 13; design §8.18.6.4).

use std::num::NonZeroU64;

use litellm_domain::ids::ModelGroupId;
use litellm_domain::jobs::bounds::{
    BatchEndpoint, BatchLine, BoundError, BoundsAggregate, ModelCaps, line_bound,
};
use serde_json::{Value, json};
use ulid::Ulid;

fn caps(max_output: u64, min_bytes: u64) -> ModelCaps {
    ModelCaps {
        max_output_tokens: max_output,
        min_bytes_per_token: NonZeroU64::new(min_bytes).unwrap(),
    }
}

fn line(url: &str, body: Value) -> BatchLine {
    let raw = json!({"custom_id": "r1", "method": "POST", "url": url, "body": body});
    BatchLine::parse(raw.to_string().as_bytes()).unwrap()
}

fn chat(extra: Value) -> BatchLine {
    let mut body = json!({"model": "m", "messages": [{"role": "user", "content": "hello there"}]});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    line("/v1/chat/completions", body)
}

#[test]
fn bound_uses_min_bytes_per_token_not_average() {
    let long = "x".repeat(4000);
    let big = chat(json!({"input_pad": long}));
    let bytes = big.body.to_string().len() as u64;
    let worst = line_bound(&big, None, &caps(10, 1));
    let halved = line_bound(&big, None, &caps(10, 2));
    assert_eq!(worst.input_tokens, bytes);
    assert_eq!(halved.input_tokens, bytes.div_ceil(2));
    let average = bytes / 4;
    assert!(
        worst.input_tokens > 3 * average,
        "the bound {} must not be near the average {average}",
        worst.input_tokens
    );
}

#[test]
fn a_trusted_count_replaces_the_conversion() {
    let counted = line_bound(&chat(json!({})), Some(7), &caps(10, 1));
    assert_eq!(counted.input_tokens, 7);
}

#[test]
fn bound_output_defaults_to_model_max_when_absent() {
    let model = caps(4096, 1);
    assert_eq!(
        line_bound(&chat(json!({})), None, &model).output_tokens,
        4096
    );
    assert_eq!(
        line_bound(&chat(json!({"max_tokens": 100})), None, &model).output_tokens,
        100
    );
    assert_eq!(
        line_bound(&chat(json!({"max_tokens": 100, "n": 3})), None, &model).output_tokens,
        300
    );
    assert_eq!(
        line_bound(
            &chat(json!({"max_completion_tokens": 50, "max_tokens": 100})),
            None,
            &model
        )
        .output_tokens,
        50
    );
    assert_eq!(
        line_bound(&chat(json!({"n": 2})), None, &model).output_tokens,
        8192
    );
    let responses = line(
        "/v1/responses",
        json!({"model": "m", "input": "hi", "max_output_tokens": 77}),
    );
    assert_eq!(line_bound(&responses, None, &model).output_tokens, 77);
}

#[test]
fn embeddings_and_moderations_have_no_output() {
    let model = caps(4096, 1);
    for url in ["/v1/embeddings", "/v1/moderations"] {
        let one = line(url, json!({"model": "m", "input": "hi"}));
        assert_eq!(line_bound(&one, None, &model).output_tokens, 0, "{url}");
    }
}

#[test]
fn image_parts_count_as_image_units() {
    let body = json!({"model": "m", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "look"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBBB"}}
    ]}]});
    let bound = line_bound(&line("/v1/chat/completions", body), None, &caps(1, 1));
    assert_eq!(bound.image_units, 2);
}

#[test]
fn lines_are_parsed_against_an_allow_list() {
    let cases: Vec<(&str, Value, BoundError)> = vec![
        ("not an object", json!([1]), BoundError::NotAnObject),
        (
            "no custom_id",
            json!({"method": "POST", "url": "/v1/embeddings", "body": {"model": "m"}}),
            BoundError::MissingField("custom_id"),
        ),
        (
            "method",
            json!({"custom_id": "a", "method": "GET", "url": "/v1/embeddings", "body": {"model": "m"}}),
            BoundError::MethodNotAllowed,
        ),
        (
            "url outside the batch endpoints",
            json!({"custom_id": "a", "method": "POST", "url": "/v1/files", "body": {"model": "m"}}),
            BoundError::UrlNotAllowed,
        ),
        (
            "url with a host",
            json!({"custom_id": "a", "method": "POST", "url": "https://evil.example/v1/embeddings", "body": {"model": "m"}}),
            BoundError::UrlNotAllowed,
        ),
        (
            "no body",
            json!({"custom_id": "a", "method": "POST", "url": "/v1/embeddings"}),
            BoundError::MissingField("body"),
        ),
        (
            "no model",
            json!({"custom_id": "a", "method": "POST", "url": "/v1/embeddings", "body": {}}),
            BoundError::MissingField("body.model"),
        ),
    ];
    for (name, value, expected) in cases {
        assert_eq!(
            BatchLine::parse(value.to_string().as_bytes()).unwrap_err(),
            expected,
            "{name}"
        );
    }
    assert_eq!(
        BatchLine::parse(b"{broken").unwrap_err(),
        BoundError::NotAnObject
    );
}

fn group() -> ModelGroupId {
    ModelGroupId::new(Ulid::new())
}

#[test]
fn batch_duplicate_custom_id_is_rejected() {
    let model = caps(10, 1);
    let first = chat(json!({}));
    let bound = line_bound(&first, None, &model);
    let g = group();
    let mut totals = BoundsAggregate::new(10);
    totals.push(&first, g, &bound).unwrap();
    assert_eq!(
        totals.push(&first, g, &bound).unwrap_err(),
        BoundError::DuplicateCustomId
    );
}

#[test]
fn batch_file_over_50000_lines_is_rejected() {
    let model = caps(10, 1);
    let g = group();
    let mut totals = BoundsAggregate::new(50_000);
    for n in 0..50_000 {
        let mut one = chat(json!({}));
        one.custom_id = format!("r{n}");
        let bound = line_bound(&one, None, &model);
        totals.push(&one, g, &bound).unwrap();
    }
    let mut over = chat(json!({}));
    over.custom_id = "r-over".to_owned();
    let bound = line_bound(&over, None, &model);
    assert_eq!(
        totals.push(&over, g, &bound).unwrap_err(),
        BoundError::TooManyLines { limit: 50_000 }
    );
}

#[test]
fn bounds_are_summed_per_endpoint_and_group() {
    let model = caps(10, 1);
    let (a, b) = (group(), group());
    let mut totals = BoundsAggregate::new(100);
    let mut add = |id: &str, url: &str, group: ModelGroupId, body: Value| {
        let mut one = line(url, body);
        one.custom_id = id.to_owned();
        let bound = line_bound(&one, Some(5), &model);
        totals.push(&one, group, &bound).unwrap();
    };
    add(
        "1",
        "/v1/chat/completions",
        a,
        json!({"model": "m", "max_tokens": 3}),
    );
    add(
        "2",
        "/v1/chat/completions",
        a,
        json!({"model": "m", "max_tokens": 4}),
    );
    add(
        "3",
        "/v1/chat/completions",
        b,
        json!({"model": "m", "max_tokens": 9}),
    );
    add(
        "4",
        "/v1/embeddings",
        a,
        json!({"model": "m", "input": "x"}),
    );
    let result = totals.finish("trusted:test");
    assert_eq!(result.len(), 3);
    let chat_a = result
        .iter()
        .find(|g| g.model_group == a && g.endpoint == BatchEndpoint::ChatCompletions)
        .unwrap();
    assert_eq!(
        (chat_a.line_count, chat_a.input_tokens, chat_a.output_tokens),
        (2, 10, 7)
    );
    let embed_a = result
        .iter()
        .find(|g| g.model_group == a && g.endpoint == BatchEndpoint::Embeddings)
        .unwrap();
    assert_eq!((embed_a.line_count, embed_a.output_tokens), (1, 0));
    assert!(result.iter().all(|g| g.computed_with == "trusted:test"));
}

fn group_bound(group: ModelGroupId, input: u64) -> litellm_domain::jobs::bounds::GroupBound {
    litellm_domain::jobs::bounds::GroupBound {
        endpoint: BatchEndpoint::ChatCompletions,
        model_group: group,
        line_count: 2,
        input_tokens: input,
        output_tokens: 7,
        image_units: 0,
        computed_with: "test".to_owned(),
    }
}

#[test]
fn bounds_digest_ignores_order_and_follows_every_quantity() {
    use litellm_domain::jobs::bounds::bounds_digest;
    let (a, b) = (
        ModelGroupId::new(Ulid::new()),
        ModelGroupId::new(Ulid::new()),
    );
    let rows = [group_bound(a, 10), group_bound(b, 20)];
    let reversed = [group_bound(b, 20), group_bound(a, 10)];
    assert_eq!(bounds_digest(&rows), bounds_digest(&reversed));
    let changed = [group_bound(a, 10), group_bound(b, 21)];
    assert_ne!(bounds_digest(&rows), bounds_digest(&changed));
    assert_ne!(bounds_digest(&rows), bounds_digest(&rows[..1]));
}
