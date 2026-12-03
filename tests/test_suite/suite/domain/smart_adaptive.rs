//! The adaptive router's pure parts (§8.24.4), worked by hand from
//! `litellm/router_strategy/adaptive_router/{classifier,bandit,signals,adaptive_router}.py`.

use litellm_domain::smart_routing::adaptive::bandit::{
    BanditError, Beta, COLD_START_MASS, Candidate, Prefs, SAMPLE_CAP, SplitMix64, apply, eligible,
    min_quality_tier, normalized_cost, prior, sample_pick, score,
};
use litellm_domain::smart_routing::adaptive::request_type::{
    RULE_COUNT, RequestType, classify, compiled_rule_count,
};
use litellm_domain::smart_routing::adaptive::signals::{
    Signals, Turn, compiled_pattern_counts, detect_response_signals, detect_user_feedback,
    increments, push_tool_calls, signature,
};
use litellm_domain::smart_routing::adaptive::turn::{ReplyFacts, reply_of, tool_results_of};
use litellm_domain::smart_routing::adaptive::{FeedbackContext, attribute};
use litellm_domain::smart_routing::profile::AdaptiveWeights;
use serde_json::{Value, json};

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

#[test]
fn request_type_classification_table() {
    use RequestType::*;
    assert_eq!(compiled_rule_count(), RULE_COUNT);
    let table = [
        ("write a python script", CodeGeneration),
        ("WRITE A PYTHON SCRIPT", CodeGeneration),
        ("implement a function to sort", CodeGeneration),
        ("explain this code", CodeUnderstanding),
        ("why is this throwing an error", CodeUnderstanding),
        ("review my code", CodeUnderstanding),
        ("design a system for payments", TechnicalDesign),
        ("should i use postgres", TechnicalDesign),
        ("how should i structure the modules", TechnicalDesign),
        ("solve the equation x+1=2", AnalyticalReasoning),
        ("what is the probability of rain", AnalyticalReasoning),
        ("draft an email to bob", Writing),
        ("make it more concise", Writing),
        ("who is ada lovelace", FactualLookup),
        ("define entropy", FactualLookup),
        ("hello there", General),
        ("", General),
        ("   ", General),
    ];
    for (text, expected) in table {
        assert_eq!(classify(text), expected, "{text:?}");
    }
    // Only the first 2000 characters are read.
    let late = format!("{} write a python script", "x".repeat(2000));
    assert_eq!(classify(&late), General);
}

#[test]
fn prior_means_and_mass_table() {
    let prefs = |tier, strengths: &[RequestType]| Prefs {
        quality_tier: tier,
        strengths: strengths.to_vec(),
    };
    let cell = prior(&prefs(1, &[]), RequestType::Writing).unwrap();
    assert!(close(cell.alpha, 3.0) && close(cell.beta, 7.0));
    let cell = prior(&prefs(2, &[RequestType::Writing]), RequestType::Writing).unwrap();
    assert!(close(cell.alpha, 8.0) && close(cell.beta, 2.0));
    // A strength elsewhere does not lift this type.
    let cell = prior(&prefs(2, &[RequestType::Writing]), RequestType::General).unwrap();
    assert!(close(cell.alpha, 5.0) && close(cell.beta, 5.0));
    // 0.7 + 0.3 is capped at 0.95.
    let cell = prior(&prefs(3, &[RequestType::Writing]), RequestType::Writing).unwrap();
    assert!(close(cell.alpha, 9.5) && close(cell.beta, 0.5));
    assert!(close(cell.alpha + cell.beta, COLD_START_MASS));
    assert_eq!(
        prior(&prefs(4, &[]), RequestType::General),
        Err(BanditError::UnsupportedTier(4))
    );
    assert_eq!(
        prior(&prefs(0, &[]), RequestType::General),
        Err(BanditError::UnsupportedTier(0))
    );
    assert_eq!(Prefs::default().quality_tier, 2);
}

#[test]
fn updates_beyond_total_mass_200_are_dropped() {
    let cell = Beta {
        alpha: 3.0,
        beta: 7.0,
    };
    assert_eq!(cell.total_samples(), 0);
    let moved = apply(cell, 1.0, 0.0);
    assert_eq!(
        moved,
        Beta {
            alpha: 4.0,
            beta: 7.0
        }
    );
    assert_eq!(moved.total_samples(), 1);
    let near = Beta {
        alpha: 100.0,
        beta: 99.0,
    };
    assert_eq!(
        apply(near, 1.0, 0.0),
        Beta {
            alpha: 101.0,
            beta: 99.0
        }
    );
    let full = Beta {
        alpha: 101.0,
        beta: 99.0,
    };
    assert!(close(full.alpha + full.beta, SAMPLE_CAP));
    assert_eq!(apply(full, 1.0, 0.0), full);
    assert_eq!(apply(full, 0.0, 0.5), full);
}

#[test]
fn equal_costs_use_the_neutral_cost_term_0_5() {
    assert!(close(normalized_cost(1.0, &[1.0, 2.0, 3.0]), 1.0));
    assert!(close(normalized_cost(2.0, &[1.0, 2.0, 3.0]), 0.5));
    assert!(close(normalized_cost(3.0, &[1.0, 2.0, 3.0]), 0.0));
    assert!(close(normalized_cost(5.0, &[5.0, 5.0]), 0.5));
    assert!(close(normalized_cost(5.0, &[]), 0.5));
    let weights = AdaptiveWeights {
        quality: 0.7,
        cost: 0.3,
    };
    assert!(close(score(0.8, 5.0, &[5.0, 5.0], &weights), 0.71));
}

fn candidates<'a>(spec: &[(&'a str, Beta, f64)]) -> Vec<Candidate<'a>> {
    spec.iter()
        .map(|(model, cell, cost)| Candidate {
            model: *model,
            cell: *cell,
            cost: *cost,
        })
        .collect()
}

#[test]
fn thompson_pick_is_deterministic_with_a_fixed_rng_and_respects_min_quality_tier() {
    let strong = Beta {
        alpha: 190.0,
        beta: 10.0,
    };
    let weak = Beta {
        alpha: 10.0,
        beta: 190.0,
    };
    let pool = candidates(&[("weak", weak, 1.0), ("strong", strong, 1.0)]);
    let weights = AdaptiveWeights {
        quality: 0.7,
        cost: 0.3,
    };
    for seed in 0..200 {
        assert_eq!(
            sample_pick(&pool, &weights, &mut SplitMix64(seed)),
            Some("strong")
        );
    }
    // Close posteriors: the same seed always gives the same pick.
    let even = Beta {
        alpha: 5.0,
        beta: 5.0,
    };
    let pool = candidates(&[("a", even, 1.0), ("b", even, 1.0)]);
    for seed in 0..20 {
        let first = sample_pick(&pool, &weights, &mut SplitMix64(seed));
        assert_eq!(sample_pick(&pool, &weights, &mut SplitMix64(seed)), first);
    }
    // A cost-only weighting picks the cheaper model whatever the posteriors.
    let pool = candidates(&[("dear", strong, 10.0), ("cheap", weak, 1.0)]);
    let cost_only = AdaptiveWeights {
        quality: 0.0,
        cost: 1.0,
    };
    assert_eq!(
        sample_pick(&pool, &cost_only, &mut SplitMix64(1)),
        Some("cheap")
    );
    // Equal scores: the first candidate wins.
    let pool = candidates(&[("first", even, 1.0), ("second", even, 1.0)]);
    assert_eq!(
        sample_pick(&pool, &cost_only, &mut SplitMix64(9)),
        Some("first")
    );
    assert_eq!(sample_pick(&[], &weights, &mut SplitMix64(1)), None);

    let models = [("a", 1u8), ("b", 2), ("c", 3)];
    let names = |min| {
        eligible(&models, |m| m.1, min)
            .iter()
            .map(|m| m.0)
            .collect::<Vec<_>>()
    };
    assert_eq!(names(None), vec!["a", "b", "c"]);
    assert_eq!(names(Some(2)), vec!["b", "c"]);
    assert_eq!(names(Some(4)), Vec::<&str>::new());
    assert_eq!(names(Some(-1)), vec!["a", "b", "c"]);
}

#[test]
fn beta_samples_stay_in_range_and_centre_on_the_mean() {
    let cell = Beta {
        alpha: 30.0,
        beta: 10.0,
    };
    let mut rng = SplitMix64(42);
    let draws: Vec<f64> = (0..4000).map(|_| cell.sample(&mut rng)).collect();
    assert!(draws.iter().all(|d| (0.0..=1.0).contains(d)));
    let mean = draws.iter().sum::<f64>() / draws.len() as f64;
    assert!((mean - 0.75).abs() < 0.02, "mean {mean}");
    // A shape below one takes the boosted path and still stays in range.
    let thin = Beta {
        alpha: 0.5,
        beta: 0.5,
    };
    assert!((0..500).all(|_| (0.0..=1.0).contains(&thin.sample(&mut rng))));
}

#[test]
fn min_quality_tier_comes_from_header_then_metadata() {
    let meta = json!({"min_quality_tier": 3});
    assert_eq!(min_quality_tier(Some("2"), Some(&meta)), Some(2));
    // A bad header means no floor and does not fall through to the metadata.
    assert_eq!(min_quality_tier(Some("abc"), Some(&meta)), None);
    assert_eq!(min_quality_tier(None, Some(&meta)), Some(3));
    assert_eq!(
        min_quality_tier(None, Some(&json!({"min_quality_tier": "2"}))),
        Some(2)
    );
    assert_eq!(
        min_quality_tier(None, Some(&json!({"min_quality_tier": 2.7}))),
        Some(2)
    );
    assert_eq!(
        min_quality_tier(None, Some(&json!({"min_quality_tier": "x"}))),
        None
    );
    assert_eq!(
        min_quality_tier(None, Some(&json!({"min_quality_tier": null}))),
        None
    );
    assert_eq!(min_quality_tier(None, Some(&json!({}))), None);
    assert_eq!(min_quality_tier(None, None), None);
}

fn feedback(prev: Option<&str>, curr: Option<&str>) -> Signals {
    detect_user_feedback(prev, curr, &[], true)
}

fn response(prev: Option<&str>, curr: Option<&str>, history: &[String], turn: &Turn) -> Signals {
    let _ = curr;
    detect_response_signals(prev, turn.assistant_content.as_deref(), history, turn)
}

#[test]
fn signal_detection_table_for_each_signal_incl_jaccard_edges_and_the_4_message_minimum() {
    assert_eq!(compiled_pattern_counts(), (3, 3));
    // Misalignment: Jaccard strictly between 0 and 0.45. {the,login} of 7 words is 0.2857.
    assert_eq!(
        feedback(Some("fix the login bug"), Some("the login page is broken")).misalignment,
        1
    );
    assert_eq!(feedback(Some("a b c"), Some("a b d e")).misalignment, 1);
    assert_eq!(
        feedback(Some("same words"), Some("same words")).misalignment,
        0
    );
    assert_eq!(
        feedback(Some("alpha beta"), Some("gamma delta")).misalignment,
        0
    );
    // Exactly 9/20 = 0.45 is not below the threshold.
    let shared = (1..=9)
        .map(|n| format!("w{n}"))
        .collect::<Vec<_>>()
        .join(" ");
    let prev = format!("{shared} p1 p2 p3 p4 p5");
    let curr = format!("{shared} c1 c2 c3 c4 c5 c6");
    assert_eq!(feedback(Some(&prev), Some(&curr)).misalignment, 0);
    assert_eq!(feedback(None, Some("x")).misalignment, 0);
    assert_eq!(feedback(Some(""), Some("x")).misalignment, 0);

    // Stagnation: Jaccard of consecutive assistant messages at least 0.5.
    let stagnation = |prev, curr| {
        let turn = Turn {
            assistant_content: Some(curr),
            ..Turn::default()
        };
        response(Some(prev), None, &[], &turn).stagnation
    };
    assert_eq!(stagnation("a b c d", "a b c e".to_owned()), 1);
    assert_eq!(stagnation("a b", "a b c d".to_owned()), 1);
    assert_eq!(stagnation("a b", "a c".to_owned()), 0);

    // Disengagement and satisfaction patterns.
    for text in [
        "never mind",
        "This isn't working",
        "I'll do it myself",
        "please stop",
        "cancel it",
    ] {
        assert_eq!(feedback(None, Some(text)).disengagement, 1, "{text}");
    }
    assert_eq!(feedback(None, Some("carry on")).disengagement, 0);
    for text in ["thanks", "That worked", "perfect", "thank you so much"] {
        assert_eq!(feedback(None, Some(text)).satisfaction, 1, "{text}");
    }
    assert_eq!(
        detect_user_feedback(None, Some("thanks"), &[], false).satisfaction,
        0
    );

    // Failure is an explicit error flag; an empty result is not a failure.
    let failed = |results: Vec<Value>| detect_user_feedback(None, None, &results, true).failure;
    assert_eq!(failed(vec![json!({"is_error": true})]), 1);
    assert_eq!(failed(vec![json!({"is_error": false})]), 0);
    assert_eq!(failed(vec![json!({"content": ""})]), 0);

    // Loop: the call's signature is already in the history twice (the third repeat).
    let call = json!({"name": "f", "arguments": {"a": 1}});
    assert_eq!(signature(&call), "f(a=1)");
    let looping = |history: &[String]| {
        let turn = Turn {
            tool_calls: vec![call.clone()],
            ..Turn::default()
        };
        detect_response_signals(None, None, history, &turn).loop_calls
    };
    assert_eq!(looping(&["f(a=1)".to_owned(), "f(a=1)".to_owned()]), 1);
    assert_eq!(looping(&["f(a=1)".to_owned()]), 0);
    assert_eq!(looping(&[]), 0);
    let nested = json!({"function": {"name": "g", "arguments": "{\"x\":1}"}});
    assert_eq!(signature(&nested), "g({\"x\":1})");

    // Exhaustion: a status or a keyword in a tool result.
    let exhausted = |status, results: Vec<Value>| {
        let turn = Turn {
            response_status: status,
            tool_results: results,
            ..Turn::default()
        };
        detect_response_signals(None, None, &[], &turn).exhaustion
    };
    assert_eq!(exhausted(Some(429), vec![]), 1);
    assert_eq!(exhausted(Some(200), vec![]), 0);
    assert_eq!(
        exhausted(None, vec![json!({"content": "Rate limit exceeded"})]),
        1
    );
    assert_eq!(exhausted(None, vec![json!({"content": "ok"})]), 0);

    // Tool-call history is kept to the newest 20.
    let mut history = Vec::new();
    let calls: Vec<Value> = (0..25).map(|n| json!({"name": format!("t{n}")})).collect();
    push_tool_calls(&mut history, &calls);
    assert_eq!(history.len(), 20);
    assert_eq!(history.first().map(String::as_str), Some("t5()"));
}

#[test]
fn increments_table_incl_loop_half_beta_and_exhaustion_zero() {
    let one = |f: fn(&mut Signals)| {
        let mut s = Signals::default();
        f(&mut s);
        increments(&s)
    };
    assert_eq!(one(|s| s.satisfaction = 1), (1.0, 0.0));
    assert_eq!(one(|s| s.misalignment = 1), (0.0, 1.0));
    assert_eq!(one(|s| s.stagnation = 1), (0.0, 1.0));
    assert_eq!(one(|s| s.disengagement = 1), (0.0, 1.0));
    assert_eq!(one(|s| s.failure = 1), (0.0, 1.0));
    assert_eq!(one(|s| s.loop_calls = 1), (0.0, 0.5));
    assert_eq!(one(|s| s.exhaustion = 1), (0.0, 0.0));
    let all = Signals {
        misalignment: 1,
        stagnation: 1,
        disengagement: 1,
        satisfaction: 1,
        failure: 1,
        loop_calls: 1,
        exhaustion: 1,
    };
    assert_eq!(increments(&all), (1.0, 4.5));
    assert!(all.any_fired() && !Signals::default().any_fired());
}

fn context(model: &str, turns: u32, credited: bool) -> FeedbackContext {
    FeedbackContext {
        model: model.to_owned(),
        request_type: RequestType::Writing,
        user_content: Some("fix the login bug".to_owned()),
        assistant_content: Some("a b c d".to_owned()),
        turn_count: turns,
        clean_credit_awarded: credited,
    }
}

#[test]
fn feedback_is_attributed_to_the_model_that_produced_the_previous_reply() {
    let turn = Turn {
        user_content: Some("thanks".to_owned()),
        assistant_content: Some("a b c e".to_owned()),
        ..Turn::default()
    };
    // Turn count 2 so far: the third turn may credit satisfaction. A general follow-up keeps the
    // previous request type.
    let result = attribute(
        Some(&context("A", 2, false)),
        "B",
        RequestType::General,
        &turn,
        &[],
    );
    assert_eq!(result.effective_request_type, RequestType::Writing);
    let a = result.cell_updates.iter().find(|u| u.model == "A").unwrap();
    assert_eq!(a.signals.satisfaction, 1);
    assert_eq!(a.request_type, RequestType::Writing);
    // The reply's own stagnation belongs to the model that wrote it.
    let b = result.cell_updates.iter().find(|u| u.model == "B").unwrap();
    assert_eq!(b.signals.stagnation, 1);
    assert_eq!(b.signals.satisfaction, 0);
    assert_eq!(result.next.model, "B");
    assert_eq!(result.next.turn_count, 3);
    assert!(result.next.clean_credit_awarded);
    assert_eq!(result.combined.satisfaction, 1);

    // Too early, or already credited: no satisfaction.
    let early = attribute(
        Some(&context("A", 1, false)),
        "B",
        RequestType::General,
        &turn,
        &[],
    );
    assert_eq!(early.combined.satisfaction, 0);
    let credited = attribute(
        Some(&context("A", 5, true)),
        "B",
        RequestType::General,
        &turn,
        &[],
    );
    assert_eq!(credited.combined.satisfaction, 0);
    assert!(credited.next.clean_credit_awarded);
}

#[test]
fn without_a_previous_turn_only_a_failed_tool_is_credited_to_the_current_model() {
    let turn = Turn {
        user_content: Some("thanks".to_owned()),
        tool_results: vec![json!({"is_error": true})],
        ..Turn::default()
    };
    let result = attribute(None, "B", RequestType::Writing, &turn, &[]);
    assert_eq!(result.cell_updates.len(), 1);
    assert_eq!(result.cell_updates[0].model, "B");
    assert_eq!(result.cell_updates[0].signals.failure, 1);
    assert_eq!(result.combined.satisfaction, 0);
    assert_eq!(result.next.turn_count, 1);
    assert!(!result.next.clean_credit_awarded);
}

#[test]
fn tool_results_are_read_from_the_newest_turn_of_each_text_endpoint() {
    let chat = json!({"messages": [
        {"role": "tool", "content": "old result"},
        {"role": "assistant", "content": "calling"},
        {"role": "tool", "content": "boom", "is_error": true},
        {"role": "user", "content": "again"},
    ]});
    let results = tool_results_of(&chat);
    assert_eq!(
        results.len(),
        1,
        "the result before the last assistant item is not new"
    );
    assert_eq!(results[0]["content"], "boom");
    assert_eq!(results[0]["is_error"], true);

    let messages = json!({"messages": [
        {"role": "assistant", "content": [{"type": "tool_use", "name": "run"}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t", "is_error": true, "content": "bad"},
            {"type": "text", "text": "try again"},
        ]},
    ]});
    let results = tool_results_of(&messages);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0]["is_error"], true);

    let responses = json!({"input": [
        {"type": "function_call", "name": "run", "arguments": "{}"},
        {"type": "function_call_output", "output": "bad", "is_error": true},
    ]});
    let results = tool_results_of(&responses);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0]["content"], "bad");

    assert!(tool_results_of(&json!({"input": "just text"})).is_empty());
    assert!(tool_results_of(&json!({})).is_empty());
}

#[test]
fn a_reply_yields_its_text_and_tool_calls_for_each_text_endpoint() {
    let chat = json!({"choices": [{"message": {
        "content": "hello",
        "tool_calls": [{"function": {"name": "run", "arguments": "{\"a\":1}"}}],
    }}]});
    let reply = reply_of(&chat);
    assert_eq!(reply.assistant_content.as_deref(), Some("hello"));
    assert_eq!(signature(&reply.tool_calls[0]), "run({\"a\":1})");

    let messages = json!({"content": [
        {"type": "text", "text": "hi"},
        {"type": "tool_use", "name": "run", "input": {"b": 2, "a": 1}},
    ]});
    let reply = reply_of(&messages);
    assert_eq!(reply.assistant_content.as_deref(), Some("hi"));
    assert_eq!(signature(&reply.tool_calls[0]), "run(a=1,b=2)");

    let responses = json!({"output": [
        {"type": "message", "content": [{"type": "output_text", "text": "done"}]},
        {"type": "function_call", "name": "run", "arguments": "{}"},
    ]});
    let reply = reply_of(&responses);
    assert_eq!(reply.assistant_content.as_deref(), Some("done"));
    assert_eq!(reply.tool_calls.len(), 1);

    assert_eq!(reply_of(&json!({"id": "x"})), ReplyFacts::default());
    assert_eq!(
        reply_of(&json!({"choices": [{"message": {"content": ""}}]})).assistant_content,
        None,
        "an empty reply is no text"
    );
}

#[test]
fn an_unpriced_candidate_takes_the_dearest_cost_and_is_never_free() {
    use litellm_domain::smart_routing::adaptive::bandit::without_cost_advantage;
    assert_eq!(
        without_cost_advantage(&[Some(1.0), None, Some(4.0)]),
        vec![1.0, 4.0, 4.0]
    );
    // Nothing priced: every cost is equal, which normalises to the neutral term.
    let all_unpriced = without_cost_advantage(&[None, None]);
    assert_eq!(all_unpriced, vec![0.0, 0.0]);
    assert!(close(normalized_cost(all_unpriced[0], &all_unpriced), 0.5));
    // The unpriced one scores like the dearest priced one: no cost advantage.
    let costs = without_cost_advantage(&[Some(1.0), None, Some(4.0)]);
    assert!(close(normalized_cost(costs[1], &costs), 0.0));
}
