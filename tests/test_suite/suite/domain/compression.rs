//! Request compression planning (design §8.23.10): the BM25 scorer, the hybrid score, the
//! protected set, tool exchanges and the greedy keep. Inputs are hand-written messages; the
//! expected numbers are worked out in the comments.

use std::collections::BTreeSet;

use litellm_domain::platform::compression::bm25::{B, K1, score, tokenize};
use litellm_domain::platform::compression::select::{
    Msg, Plan, Protected, Role, Scores, Skip, default_target, extract_key, hybrid, plan, stub_text,
    truncate_text,
};

fn msg(role: Role, text: &str, tokens: u64) -> Msg {
    Msg {
        role,
        text: text.to_owned(),
        tokens,
        cache_control: false,
        tool_use_ids: Vec::new(),
        tool_result_ids: Vec::new(),
    }
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-12
}

#[test]
fn bm25_golden_on_a_fixed_corpus() {
    // n = 2, "alpha" is in one document: idf = ln((2 - 1 + 0.5) / (1 + 0.5) + 1) = ln 2.
    // d0 has 2 tokens, d1 has 3, so avgdl = 2.5 and for d0 tf = 1:
    // ln2 * 1 * 2.5 / (1 + 1.5 * (1 - 0.75 + 0.75 * 2 / 2.5)) = ln2 * 2.5 / 2.275.
    let docs = vec!["alpha beta".to_owned(), "gamma delta gamma".to_owned()];
    let scores = score("alpha", &docs, K1, B);
    assert!(close(scores[0], std::f64::consts::LN_2 * 2.5 / 2.275));
    assert_eq!(scores[1], 0.0);
    assert_eq!(tokenize("Foo-Bar_9 baz"), ["foo", "bar_9", "baz"]);
}

#[test]
fn bm25_prefix_expansion_needs_four_characters() {
    let docs = vec!["authentication flow".to_owned(), "category list".to_owned()];
    assert!(score("auth", &docs, K1, B)[0] > 0.0);
    assert_eq!(score("cat", &docs, K1, B)[1], 0.0);
    assert_eq!(score("", &docs, K1, B), [0.0, 0.0]);
}

#[test]
fn hybrid_score_is_min_max_normalized_with_0_4_0_6_weights() {
    // bm25 [0, 5, 10] -> [0, .5, 1]; embedding [2, 2, 4] -> [0, 0, 1].
    let scores = hybrid(&[0.0, 5.0, 10.0], &[2.0, 2.0, 4.0]);
    assert!(close(scores.0[0], 0.0));
    assert!(close(scores.0[1], 0.4 * 0.5));
    assert!(close(scores.0[2], 1.0));
    assert_eq!(hybrid(&[3.0, 3.0], &[1.0, 2.0]).0[0], 0.0);
}

fn conversation() -> Vec<Msg> {
    let mut msgs = vec![
        msg(Role::System, "rules", 10),
        msg(Role::User, "old question one", 400),
        msg(Role::Assistant, "old answer one", 400),
        msg(Role::User, "old question two", 400),
        msg(Role::Assistant, "old answer two", 400),
        msg(Role::User, "the live question", 50),
    ];
    msgs.push(msg(Role::Assistant, "the last answer", 50));
    msgs
}

#[test]
fn protected_set_is_never_compressed_including_before_the_last_cache_control() {
    let mut msgs = conversation();
    msgs[2].cache_control = true;
    let protected = Protected::of(&msgs);
    // system, everything up to the breakpoint, the last user and the last assistant message.
    assert_eq!(
        protected.indices().iter().copied().collect::<Vec<_>>(),
        [0, 1, 2, 5, 6]
    );
    let chosen = plan(&msgs, 100, 10, &protected, &Scores::default()).unwrap();
    for index in protected.indices() {
        assert!(
            chosen.keep.contains(index),
            "message {index} was compressed"
        );
        assert!(!chosen.stubs.contains(index));
    }
    assert_eq!(chosen.stubs, BTreeSet::from([3, 4]));
}

#[test]
fn a_request_within_the_trigger_is_left_alone() {
    let msgs = conversation();
    let protected = Protected::of(&msgs);
    assert_eq!(
        plan(&msgs, 10_000, 7_000, &protected, &Scores::default()),
        Err(Skip::BelowTrigger)
    );
}

fn exchange() -> Vec<Msg> {
    let mut call = msg(Role::Assistant, "calling", 300);
    call.tool_use_ids = vec!["t1".to_owned()];
    let mut result = msg(Role::User, "tool output", 300);
    result.tool_result_ids = vec!["t1".to_owned()];
    vec![
        msg(Role::System, "rules", 10),
        msg(Role::User, "first question", 20),
        call,
        result,
        msg(Role::Assistant, "an answer", 20),
        msg(Role::User, "the live question", 20),
        msg(Role::Assistant, "the last answer", 20),
    ]
}

#[test]
fn tool_exchange_is_kept_or_dropped_as_a_unit() {
    let msgs = exchange();
    let protected = Protected::of(&msgs);
    let dropped: Plan = plan(&msgs, 100, 150, &protected, &Scores::default()).unwrap();
    assert_eq!(dropped.dropped, BTreeSet::from([2, 3]));
    assert!(!dropped.keep.contains(&2) && !dropped.keep.contains(&3));
    let scores = Scores(vec![0.0, 0.0, 9.0, 1.0, 0.0, 0.0, 0.0]);
    let kept = plan(&msgs, 100, 1_000, &protected, &scores).unwrap();
    assert!(kept.keep.contains(&2) && kept.keep.contains(&3));
    assert!(kept.dropped.is_empty());
}

#[test]
fn a_tool_call_without_its_answer_skips_compression() {
    let mut msgs = exchange();
    msgs[3].tool_result_ids = vec!["other".to_owned()];
    let protected = Protected::of(&msgs);
    assert_eq!(
        plan(&msgs, 100, 150, &protected, &Scores::default()),
        Err(Skip::InvalidToolSequence)
    );
}

#[test]
fn greedy_keep_stops_at_trigger_times_7_over_10() {
    assert_eq!(default_target(200_000), 140_000);
    let msgs = vec![
        msg(Role::System, "rules", 10),
        msg(Role::Other, "a", 30),
        msg(Role::Other, "b", 30),
        msg(Role::Other, "c", 30),
        msg(Role::User, "ask", 10),
        msg(Role::Assistant, "last", 10),
    ];
    let protected = Protected::of(&msgs);
    // trigger 100 -> target 70: the protected 30 tokens leave room for one 30 token message
    // (the next one would reach 90), and the best scored goes first.
    let scores = Scores(vec![0.0, 1.0, 3.0, 2.0, 0.0, 0.0]);
    let chosen = plan(&msgs, 100, default_target(100), &protected, &scores).unwrap();
    assert!(chosen.keep.contains(&2), "the best scored message is kept");
    assert_eq!(chosen.stubs, BTreeSet::from([1, 3]));
}

#[test]
fn a_message_too_large_to_fit_is_cut_when_budget_is_left() {
    let long = (0..200)
        .map(|i| format!("line {i}"))
        .collect::<Vec<_>>()
        .join("\n");
    let msgs = vec![
        msg(Role::System, "rules", 10),
        msg(Role::Other, &long, 1_000),
        msg(Role::User, "ask", 10),
        msg(Role::Assistant, "last", 10),
    ];
    let protected = Protected::of(&msgs);
    let chosen = plan(
        &msgs,
        500,
        400,
        &protected,
        &Scores(vec![0.0, 1.0, 0.0, 0.0]),
    )
    .unwrap();
    assert_eq!(chosen.truncate.get(&1), Some(&370));
    let cut = truncate_text(&long, 370);
    assert!(cut.contains("...[truncated for context window]..."));
    assert!(cut.starts_with("line 0\n") && cut.ends_with("line 199"));
}

#[test]
fn stub_text_never_contains_the_dropped_content() {
    let secret = "# notes/plan.md\nthe launch code is 12345\nand more";
    let mut used = BTreeSet::new();
    let key = extract_key(secret, 4, &mut used);
    assert_eq!(key, "plan.md");
    let stub = stub_text(&key, secret);
    assert!(!stub.contains("launch code") && !stub.contains("12345"));
    assert!(stub.contains("plan.md") && stub.contains("3 lines"));
    assert_eq!(extract_key(secret, 4, &mut used), "plan.md_2");
    assert_eq!(extract_key("no path here", 7, &mut used), "message_7");
}
