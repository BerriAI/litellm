use litellm_domain::cache::{
    BreakpointDialect, CachePolicy, MAX_CACHE_CONTROL_BLOCKS, Marking, openai_takes_breakpoint,
    tool_marks,
};
use serde_json::{Value, json};

fn policy(value: Value) -> CachePolicy {
    serde_json::from_value(value).unwrap()
}

fn points(points: Value) -> CachePolicy {
    policy(json!({ "cache_control_injection_points": points }))
}

fn auto() -> CachePolicy {
    policy(json!({ "auto_cache_control": true }))
}

fn ephemeral() -> Value {
    json!({ "type": "ephemeral" })
}

fn conversation() -> Vec<Value> {
    vec![
        json!({"role": "system", "content": "rules"}),
        json!({"role": "user", "content": "first question"}),
        json!({"role": "assistant", "content": "first answer"}),
        json!({"role": "user", "content": "second question"}),
    ]
}

fn inject(policy: &CachePolicy, messages: &mut [Value], external: usize) -> usize {
    policy.inject_cache_control(Marking {
        messages,
        system: None,
        external,
        dialect: BreakpointDialect::Anthropic,
    })
}

fn marked(messages: &[Value]) -> Vec<usize> {
    messages
        .iter()
        .enumerate()
        .filter(|(_, m)| m.to_string().contains("cache_control"))
        .map(|(i, _)| i)
        .collect()
}

#[test]
fn a_point_names_a_message_target_or_it_does_not_load() {
    let ok: CachePolicy = points(json!([
        {"location": "message", "role": "system"},
        {"location": "message", "index": -1, "control": {"type": "ephemeral", "ttl": "1h"}},
    ]));
    assert_eq!(ok.cache_control_injection_points.len(), 2);
    for refused in [
        json!([{"location": "tool_config"}]),
        json!([{"location": "message"}]),
        json!([{"location": "message", "role": "moderator"}]),
        json!([{"location": "message", "role": "user", "extra": 1}]),
        json!([{"location": "message", "role": "user", "control": {"type": "persistent"}}]),
        json!([{"location": "message", "role": "user", "control": {"type": "ephemeral", "ttl": "2h"}}]),
    ] {
        let parsed = serde_json::from_value::<CachePolicy>(
            json!({"cache_control_injection_points": refused}),
        );
        assert!(parsed.is_err(), "{refused} must not load");
    }
}

#[test]
fn a_group_without_points_or_defaults_marks_nothing() {
    let mut messages = conversation();
    assert_eq!(inject(&CachePolicy::default(), &mut messages, 0), 0);
    assert_eq!(messages, conversation());
}

#[test]
fn a_role_point_marks_every_message_with_that_role_and_text_becomes_a_block() {
    let mut messages = conversation();
    let added = inject(
        &points(json!([{"location": "message", "role": "user"}])),
        &mut messages,
        0,
    );
    assert_eq!(added, 2);
    assert_eq!(marked(&messages), vec![1, 3]);
    assert_eq!(
        messages[1]["content"],
        json!([{"type": "text", "text": "first question", "cache_control": ephemeral()}])
    );
    assert_eq!(messages[2]["content"], json!("first answer"));
}

#[test]
fn a_list_message_is_marked_on_its_last_block_that_takes_a_mark() {
    let mut messages = vec![json!({"role": "assistant", "content": [
        {"type": "text", "text": "answer"},
        {"type": "thinking", "thinking": "hm", "signature": "s"},
    ]})];
    let added = inject(
        &points(
            json!([{"location": "message", "index": 0, "control": {"type": "ephemeral", "ttl": "1h"}}]),
        ),
        &mut messages,
        0,
    );
    assert_eq!(added, 1);
    assert_eq!(
        messages[0]["content"][0]["cache_control"],
        json!({"type": "ephemeral", "ttl": "1h"})
    );
    assert!(messages[0]["content"][1].get("cache_control").is_none());
}

#[test]
fn an_index_counts_from_the_end_when_negative_and_out_of_range_names_nothing() {
    let last = points(json!([{"location": "message", "index": -1}]));
    let mut messages = conversation();
    assert_eq!(inject(&last, &mut messages, 0), 1);
    assert_eq!(marked(&messages), vec![3]);
    for index in [4, -5, 100] {
        let mut messages = conversation();
        let outside = points(json!([{"location": "message", "index": index}]));
        assert_eq!(inject(&outside, &mut messages, 0), 0, "index {index}");
        assert_eq!(messages, conversation());
    }
}

#[test]
fn an_index_wins_over_a_role_on_the_same_point() {
    let mut messages = conversation();
    inject(
        &points(json!([{"location": "message", "role": "user", "index": 0}])),
        &mut messages,
        0,
    );
    assert_eq!(marked(&messages), vec![0]);
}

#[test]
fn a_message_without_content_is_left_unmarked_and_costs_no_slot() {
    let mut messages = vec![
        json!({"role": "assistant", "content": null, "tool_calls": [{"id": "1", "type": "function"}]}),
        json!({"role": "user", "content": "go"}),
    ];
    let added = inject(
        &points(
            json!([{"location": "message", "role": "assistant"}, {"location": "message", "index": -1}]),
        ),
        &mut messages,
        0,
    );
    assert_eq!(added, 1);
    assert_eq!(marked(&messages), vec![1]);
}

#[test]
fn a_client_mark_is_counted_against_the_cap_and_never_overwritten() {
    let client = json!({"type": "ephemeral", "ttl": "1h"});
    let mut messages = vec![
        json!({"role": "user", "content": [{"type": "text", "text": "a", "cache_control": client}]}),
        json!({"role": "user", "content": "b"}),
        json!({"role": "user", "content": "c"}),
        json!({"role": "user", "content": "d"}),
        json!({"role": "user", "content": "e"}),
    ];
    let added = inject(
        &points(json!([{"location": "message", "role": "user"}])),
        &mut messages,
        0,
    );
    assert_eq!(MAX_CACHE_CONTROL_BLOCKS, 4);
    assert_eq!(added, 3, "one slot of four was the client's");
    assert_eq!(marked(&messages), vec![0, 1, 2, 3]);
    assert_eq!(messages[0]["content"][0]["cache_control"], client);
    assert_eq!(messages[4]["content"], json!("e"));
}

#[test]
fn points_are_applied_in_configuration_order_so_earlier_ones_win_scarce_slots() {
    let mut messages = vec![
        json!({"role": "user", "content": [{"type": "text", "text": "a", "cache_control": ephemeral()}]}),
        json!({"role": "user", "content": [{"type": "text", "text": "b", "cache_control": ephemeral()}]}),
        json!({"role": "user", "content": [{"type": "text", "text": "c", "cache_control": ephemeral()}]}),
        json!({"role": "assistant", "content": "answer"}),
        json!({"role": "system", "content": "rules"}),
    ];
    let first_assistant = points(json!([
        {"location": "message", "role": "assistant"},
        {"location": "message", "role": "system"},
    ]));
    assert_eq!(inject(&first_assistant, &mut messages, 0), 1);
    assert_eq!(marked(&messages), vec![0, 1, 2, 3]);
}

#[test]
fn the_clients_tool_marks_reserve_slots_under_the_anthropic_dialect_only() {
    let conf = points(json!([{"location": "message", "role": "user"}]));
    let many = || {
        (0..4)
            .map(|i| json!({"role": "user", "content": format!("m{i}")}))
            .collect::<Vec<_>>()
    };
    let mut anthropic = many();
    assert_eq!(inject(&conf, &mut anthropic, 3), 1);
    let mut openai = many();
    let added = conf.inject_cache_control(Marking {
        messages: &mut openai,
        system: None,
        external: 3,
        dialect: BreakpointDialect::OpenAi,
    });
    assert_eq!(added, 4);
}

#[test]
fn tool_marks_count_a_mark_at_the_top_level_or_under_function() {
    let tools = [
        json!({"type": "function", "function": {"name": "a"}}),
        json!({"type": "function", "function": {"name": "b", "cache_control": ephemeral()}}),
        json!({"name": "c", "cache_control": ephemeral()}),
        json!({"name": "d", "cache_control": null}),
        json!({"name": "e", "prompt_cache_breakpoint": {"mode": "explicit"}}),
    ];
    assert_eq!(tool_marks(&tools), 3);
}

#[test]
fn the_system_prompt_of_a_messages_request_is_marked_first_and_spends_the_budget() {
    let conf = points(json!([
        {"location": "message", "role": "system"},
        {"location": "message", "role": "user"},
    ]));
    let mut system = json!("rules");
    let mut messages: Vec<Value> = (0..5)
        .map(|i| json!({"role": "user", "content": format!("m{i}")}))
        .collect();
    let added = conf.inject_cache_control(Marking {
        messages: &mut messages,
        system: Some(&mut system),
        external: 0,
        dialect: BreakpointDialect::Anthropic,
    });
    assert_eq!(added, 4);
    assert_eq!(
        system,
        json!([{"type": "text", "text": "rules", "cache_control": ephemeral()}])
    );
    assert_eq!(marked(&messages), vec![0, 1, 2]);
}

#[test]
fn a_marked_system_prompt_is_kept_and_a_request_without_one_has_nothing_to_mark() {
    let conf = points(json!([{"location": "message", "role": "system"}]));
    let kept = json!([{"type": "text", "text": "rules", "cache_control": {"type": "ephemeral", "ttl": "1h"}}]);
    let mut system = kept.clone();
    let mut messages = vec![json!({"role": "user", "content": "go"})];
    let added = conf.inject_cache_control(Marking {
        messages: &mut messages,
        system: Some(&mut system),
        external: 0,
        dialect: BreakpointDialect::Anthropic,
    });
    assert_eq!((added, system), (0, kept));
    let none = conf.inject_cache_control(Marking {
        messages: &mut messages,
        system: None,
        external: 0,
        dialect: BreakpointDialect::Anthropic,
    });
    assert_eq!(none, 0);
    assert_eq!(messages, vec![json!({"role": "user", "content": "go"})]);
}

#[test]
fn the_defaults_mark_the_system_prompt_and_the_last_message() {
    let mut messages = conversation();
    assert_eq!(inject(&auto(), &mut messages, 0), 2);
    assert_eq!(marked(&messages), vec![0, 3]);
}

#[test]
fn the_defaults_stand_down_on_any_client_mark_but_configured_points_do_not() {
    let client_marked = || {
        let mut messages = conversation();
        messages[1] = json!({"role": "user", "content": [
            {"type": "text", "text": "q", "cache_control": ephemeral()}
        ]});
        messages
    };
    let mut messages = client_marked();
    assert_eq!(inject(&auto(), &mut messages, 0), 0);
    assert_eq!(messages, client_marked());
    let mut tool_marked = conversation();
    assert_eq!(
        inject(&auto(), &mut tool_marked, 1),
        0,
        "a tool mark is a client mark"
    );
    let mut messages = client_marked();
    let configured = points(json!([{"location": "message", "index": -1}]));
    assert_eq!(inject(&configured, &mut messages, 0), 1);
    assert_eq!(marked(&messages), vec![1, 3]);
}

#[test]
fn configured_points_replace_the_defaults() {
    let both = policy(json!({
        "auto_cache_control": true,
        "cache_control_injection_points": [{"location": "message", "index": 1}],
    }));
    let mut messages = conversation();
    assert_eq!(inject(&both, &mut messages, 0), 1);
    assert_eq!(marked(&messages), vec![1]);
}

#[test]
fn the_openai_dialect_writes_a_breakpoint_on_the_last_part_and_skips_assistant_messages() {
    let mut messages = vec![
        json!({"role": "system", "content": "rules"}),
        json!({"role": "assistant", "content": "answer"}),
        json!({"role": "user", "content": [
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}},
        ]}),
    ];
    let conf = points(json!([
        {"location": "message", "role": "system"},
        {"location": "message", "role": "assistant"},
        {"location": "message", "index": -1},
    ]));
    let added = conf.inject_cache_control(Marking {
        messages: &mut messages,
        system: None,
        external: 0,
        dialect: BreakpointDialect::OpenAi,
    });
    assert_eq!(added, 2);
    assert_eq!(
        messages[0]["content"],
        json!([{"type": "text", "text": "rules", "prompt_cache_breakpoint": {"mode": "explicit"}}])
    );
    assert_eq!(messages[1]["content"], json!("answer"));
    assert_eq!(
        messages[2]["content"][1]["prompt_cache_breakpoint"],
        json!({"mode": "explicit"})
    );
    assert!(
        !messages
            .iter()
            .any(|m| m.to_string().contains("cache_control"))
    );
}

#[test]
fn openai_models_take_the_breakpoint_from_gpt_5_6_and_not_as_o_series_or_fine_tunes() {
    for model in [
        "gpt-5.6",
        "gpt-5.6-sol",
        "gpt-6",
        "openai/gpt-5.7-mini",
        "GPT-5.10",
    ] {
        assert!(openai_takes_breakpoint(model), "{model}");
    }
    for model in [
        "gpt-5",
        "gpt-5.5",
        "gpt-4o",
        "gpt-4.1",
        "o3",
        "o4-mini",
        "ft:gpt-5.6:acme",
        "claude-sonnet",
        "gpt-",
    ] {
        assert!(!openai_takes_breakpoint(model), "{model}");
    }
}

#[test]
fn the_cache_policy_stays_closed_to_unknown_fields_and_defaults_to_no_points() {
    let off = CachePolicy::default();
    assert!(off.cache_control_injection_points.is_empty() && !off.auto_cache_control);
    assert!(serde_json::from_value::<CachePolicy>(json!({"cache_control_injection": []})).is_err());
}
