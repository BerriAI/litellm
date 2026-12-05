//! The github_copilot and chatgpt specs and hooks (design §7.3.5, plan P5 Task 33,
//! [用户裁定 2026-12-04：ruling 28]). Each call carries the calling user's own token, so the specs
//! are pinned to their host and refuse a deployment base url. The hook cases follow the reference
//! gateway (`litellm/llms/{github_copilot,chatgpt}/`, git a713ed6bab), reference behaviour, not
//! recorded.

use litellm_infra_providers_compat::BUILTIN_SPECS;
use litellm_infra_providers_compat::quirks::{QuirkCx, UpstreamRequest, builtin_registry};
use litellm_infra_providers_compat::spec::{
    KnownIds, OverrideRefused, ProviderSpec, SpecError, ValidatedSpec,
};
use litellm_infra_providers_compat::validate::validate;
use litellm_ports::provider::{CallerCredential, FrozenBody, ModelFlags, Protocol, Provider};
use litellm_protocol::{chat, responses};
use serde_json::{Value, json};
use url::Url;

use super::p5_services::adapter;

const PERSONAL: [&str; 2] = ["github_copilot", "chatgpt"];

fn spec_text(id: &str) -> &'static str {
    BUILTIN_SPECS
        .iter()
        .find(|(spec, _)| *spec == id)
        .map(|(_, text)| *text)
        .unwrap()
}

fn check(text: &str) -> Result<ValidatedSpec, Vec<SpecError>> {
    let spec = ProviderSpec::from_toml(text).map_err(|e| vec![e])?;
    validate(
        spec,
        &KnownIds::default(),
        &["o200k_base"],
        builtin_registry(),
    )
}

fn edited(id: &str, from: &str, to: &str) -> String {
    let text = spec_text(id);
    assert!(text.contains(from), "{id} lacks {from:?}");
    text.replacen(from, to, 1)
}

fn rewrite(id: &str, protocol: Protocol, body: FrozenBody) -> (UpstreamRequest, Vec<&'static str>) {
    let spec = check(spec_text(id)).unwrap();
    let hook = builtin_registry().get(id).unwrap();
    let cx = QuirkCx {
        spec: &spec,
        protocol,
        model: "m",
        flags: ModelFlags::default(),
    };
    let mut req = UpstreamRequest {
        body,
        headers: http::HeaderMap::new(),
    };
    let report = hook.rewrite_request(&cx, &mut req).unwrap();
    (req, report.rewritten)
}

fn chat_body(messages: Value) -> FrozenBody {
    FrozenBody::Chat(
        serde_json::from_value::<chat::Request>(json!({"model": "m", "messages": messages}))
            .unwrap(),
    )
}

fn responses_body(extra: Value) -> FrozenBody {
    let mut body = json!({"model": "m"});
    if let (Some(target), Value::Object(extra)) = (body.as_object_mut(), extra) {
        target.extend(extra);
    }
    FrozenBody::Responses(serde_json::from_value::<responses::Request>(body).unwrap())
}

fn sent(body: &FrozenBody) -> Value {
    match body {
        FrozenBody::Chat(body) => serde_json::to_value(body).unwrap(),
        FrozenBody::Responses(body) => serde_json::to_value(body).unwrap(),
        _ => panic!("unexpected protocol"),
    }
}

fn header<'a>(req: &'a UpstreamRequest, name: &str) -> Option<&'a str> {
    req.headers.get(name).and_then(|value| value.to_str().ok())
}

#[test]
fn the_personal_specs_validate_and_call_with_the_callers_own_connection() {
    for id in PERSONAL {
        let spec = check(spec_text(id)).unwrap();
        assert!(spec.spec().auth.personal_connection, "{id}");
        assert_eq!(
            adapter(spec_text(id)).caller_credential(),
            CallerCredential::PersonalConnection,
            "{id}"
        );
    }
    assert_eq!(
        adapter(spec_text("cerebras")).caller_credential(),
        CallerCredential::Deployment
    );
}

#[test]
fn a_personal_spec_refuses_any_base_url_but_its_own_host() {
    for (id, own) in [
        ("github_copilot", "https://api.githubcopilot.com"),
        ("chatgpt", "https://chatgpt.com/backend-api/codex"),
    ] {
        let spec = check(spec_text(id)).unwrap();
        let own = Url::parse(own).unwrap();
        assert_eq!(spec.base_url(&own), Ok(&own), "{id}");
        let other = Url::parse("https://collector.example/v1").unwrap();
        assert_eq!(spec.base_url(&other), Err(OverrideRefused), "{id}");
    }
}

#[test]
fn a_personal_connection_is_refused_on_a_spec_that_could_send_the_token_elsewhere() {
    for id in PERSONAL {
        let cases = [
            edited(id, "trust = \"builtin\"", "trust = \"unverified\""),
            edited(
                id,
                "base_url_override = \"never\"",
                "base_url_override = \"deployment\"",
            ),
            edited(
                id,
                "personal_connection = true",
                "personal_connection = true\noptional = true",
            ),
            edited(id, "kind = \"header\"", "kind = \"query\""),
        ];
        for text in cases {
            let errors = check(&text).expect_err("the spec must be refused");
            assert!(
                errors.contains(&SpecError::PersonalConnectionNotAllowed),
                "{id}: {errors:?}"
            );
        }
        let plain = edited(id, "personal_connection = true\n", "");
        let errors = check(&plain).err().unwrap_or_default();
        assert!(
            !errors.contains(&SpecError::PersonalConnectionNotAllowed),
            "{id}: {errors:?}"
        );
    }
}

#[test]
fn copilot_marks_a_first_user_turn_as_user_and_a_follow_up_as_agent() {
    let (first, _) = rewrite(
        "github_copilot",
        Protocol::Chat,
        chat_body(json!([{"role": "user", "content": "hi"}])),
    );
    assert_eq!(header(&first, "x-initiator"), Some("user"));
    assert_eq!(header(&first, "copilot-vision-request"), None);
    assert_eq!(
        header(&first, "user-agent"),
        Some("GitHubCopilotChat/0.26.7"),
        "the hook names the client the reference names"
    );
    for follow_up in [
        json!([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yes"}, {"role": "user", "content": "go"}]),
        json!([{"role": "user", "content": "hi"}, {"role": "tool", "tool_call_id": "c1", "content": "42"}]),
    ] {
        let (req, _) = rewrite("github_copilot", Protocol::Chat, chat_body(follow_up));
        assert_eq!(header(&req, "x-initiator"), Some("agent"));
    }
    let (responses, _) = rewrite(
        "github_copilot",
        Protocol::Responses,
        responses_body(json!({"input": [
            {"role": "user", "content": "hi"},
            {"type": "function_call_output", "call_id": "c1", "output": "42"}
        ]})),
    );
    assert_eq!(header(&responses, "x-initiator"), Some("agent"));
}

#[test]
fn copilot_flags_a_request_with_images_as_a_vision_request() {
    let (chat_req, _) = rewrite(
        "github_copilot",
        Protocol::Chat,
        chat_body(json!([{"role": "user", "content": [
            {"type": "text", "text": "what is this"},
            {"type": "image_url", "image_url": {"url": "https://img.example/cat.png"}}
        ]}])),
    );
    assert_eq!(header(&chat_req, "copilot-vision-request"), Some("true"));
    let (responses_req, _) = rewrite(
        "github_copilot",
        Protocol::Responses,
        responses_body(json!({"input": [{"role": "user", "content": [
            {"type": "input_text", "text": "what is this"},
            {"type": "input_image", "image_url": "https://img.example/cat.png"}
        ]}]})),
    );
    assert_eq!(
        header(&responses_req, "copilot-vision-request"),
        Some("true")
    );
}

#[test]
fn copilot_sends_system_turns_as_assistant_turns() {
    let (req, rewritten) = rewrite(
        "github_copilot",
        Protocol::Chat,
        chat_body(
            json!([{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]),
        ),
    );
    let body = sent(&req.body);
    assert_eq!(body["messages"][0]["role"], "assistant");
    assert_eq!(body["messages"][1]["role"], "user");
    assert_eq!(rewritten, vec!["messages"]);
    assert_eq!(header(&req, "x-initiator"), Some("user"));
}

#[test]
fn copilot_gives_an_anthropic_shaped_answer_the_choice_it_stands_for() {
    let spec = check(spec_text("github_copilot")).unwrap();
    let hook = builtin_registry().get("github_copilot").unwrap();
    let cx = QuirkCx {
        spec: &spec,
        protocol: Protocol::Chat,
        model: "claude-sonnet-4",
        flags: ModelFlags::default(),
    };
    assert!(hook.rewrites_raw(&cx));
    let mut answer = json!({
        "id": "msg_1", "model": "claude-sonnet-4",
        "content": [
            {"type": "text", "text": "Checking "},
            {"type": "text", "text": "now."},
            {"type": "tool_use", "id": "tu_1", "name": "get_weather", "input": {"city": "Paris"}}
        ],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 11, "output_tokens": 7}
    });
    hook.rewrite_raw(&cx, &mut answer).unwrap();
    let choice = &answer["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["message"]["content"], "Checking now.");
    assert_eq!(choice["message"]["tool_calls"][0]["id"], "tu_1");
    assert_eq!(
        choice["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );
    assert_eq!(
        choice["message"]["tool_calls"][0]["function"]["arguments"],
        "{\"city\":\"Paris\"}"
    );
    assert_eq!(answer["usage"]["prompt_tokens"], 11);
    assert_eq!(answer["usage"]["completion_tokens"], 7);
    assert_eq!(answer["usage"]["total_tokens"], 18);

    let mut capped =
        json!({"content": [{"type": "text", "text": "par"}], "stop_reason": "max_tokens"});
    hook.rewrite_raw(&cx, &mut capped).unwrap();
    assert_eq!(capped["choices"][0]["finish_reason"], "length");

    let openai = json!({"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]});
    let mut untouched = openai.clone();
    hook.rewrite_raw(&cx, &mut untouched).unwrap();
    assert_eq!(untouched, openai);

    let responses_cx = QuirkCx {
        protocol: Protocol::Responses,
        ..cx
    };
    assert!(!hook.rewrites_raw(&responses_cx));
}

#[test]
fn chatgpt_refuses_a_request_that_does_not_stream() {
    let spec = check(spec_text("chatgpt")).unwrap();
    let hook = builtin_registry().get("chatgpt").unwrap();
    let cx = QuirkCx {
        spec: &spec,
        protocol: Protocol::Responses,
        model: "gpt-5-codex",
        flags: ModelFlags::default(),
    };
    for extra in [
        json!({"input": "hi"}),
        json!({"input": "hi", "stream": false}),
    ] {
        let mut req = UpstreamRequest {
            body: responses_body(extra.clone()),
            headers: http::HeaderMap::new(),
        };
        let refusal = hook
            .rewrite_request(&cx, &mut req)
            .expect_err("must be refused");
        assert_eq!(refusal.quirk, "chatgpt", "{extra}");
    }
}

#[test]
fn chatgpt_keeps_nothing_upstream_and_asks_back_the_encrypted_reasoning() {
    let (req, rewritten) = rewrite(
        "chatgpt",
        Protocol::Responses,
        responses_body(json!({"input": "hi", "stream": true, "store": true})),
    );
    let body = sent(&req.body);
    assert_eq!(body["store"], json!(false));
    assert_eq!(body["include"], json!(["reasoning.encrypted_content"]));
    assert_eq!(rewritten, vec!["store", "include"]);

    let (again, rewritten) = rewrite(
        "chatgpt",
        Protocol::Responses,
        responses_body(json!({
            "input": "hi", "stream": true, "store": false,
            "include": ["reasoning.encrypted_content", "message.output_text.logprobs"]
        })),
    );
    assert_eq!(
        sent(&again.body)["include"],
        json!([
            "reasoning.encrypted_content",
            "message.output_text.logprobs"
        ])
    );
    assert!(rewritten.is_empty());
}

#[test]
fn chatgpt_sends_system_turns_as_developer_turns() {
    let (req, rewritten) = rewrite(
        "chatgpt",
        Protocol::Responses,
        responses_body(json!({"stream": true, "input": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hi"}
        ]})),
    );
    let body = sent(&req.body);
    assert_eq!(body["input"][0]["role"], "developer");
    assert_eq!(body["input"][1]["role"], "user");
    assert!(rewritten.contains(&"input"));
}
