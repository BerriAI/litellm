//! The rules between a classified tier and a picked group (design §8.24.3): escalation, stall
//! escalation, the plan-mode floor, context-window placement, the modality and health gates, the
//! sentinels read from the newest ask, and the output ceiling of a tier's model.

use std::collections::BTreeMap;

use litellm_domain::smart_routing::complexity::post::{
    GroupFacts, Ladder, PlaceError, PlaceInput, detect_stalled_task, housekeeping_sentinel,
    human_asks_newest_first, newest_turn_is_human_ask, place, plan_mode_sentinel, reminder_markers,
    strip_reminder_blocks, tier_output_cap,
};
use litellm_domain::smart_routing::decision::Cause;
use litellm_domain::smart_routing::profile::{ComplexityCfg, MaxTokensFromTier};
use serde_json::{Value, json};

fn cfg() -> ComplexityCfg {
    serde_json::from_value(json!({"tiers": {
        "SIMPLE": "s", "MEDIUM": "m", "COMPLEX": "c", "REASONING": "r"
    }}))
    .unwrap()
}

fn pools() -> BTreeMap<String, Vec<String>> {
    ["SIMPLE", "MEDIUM", "COMPLEX", "REASONING"]
        .into_iter()
        .zip(["s", "m", "c", "r"])
        .map(|(tier, group)| (tier.to_owned(), vec![group.to_owned()]))
        .collect()
}

fn facts(entries: &[(&str, GroupFacts)]) -> BTreeMap<String, GroupFacts> {
    entries
        .iter()
        .map(|(group, facts)| ((*group).to_owned(), *facts))
        .collect()
}

fn group(window: u64) -> GroupFacts {
    GroupFacts {
        window: Some(window),
        window_unknown: false,
        accepts_images: true,
        healthy: true,
    }
}

struct Case {
    ladder: Ladder,
    pools: BTreeMap<String, Vec<String>>,
    facts: BTreeMap<String, GroupFacts>,
}

impl Case {
    fn new(facts: BTreeMap<String, GroupFacts>) -> Case {
        Case {
            ladder: Ladder::of(&cfg()),
            pools: pools(),
            facts,
        }
    }

    fn input(&self) -> PlaceInput<'_> {
        PlaceInput {
            ladder: &self.ladder,
            pools: &self.pools,
            facts: &self.facts,
            fallback_tier: None,
            default_group: Some("default"),
            escalation_keyword: false,
            stalled: false,
            plan_floor: None,
            needed_tokens: None,
            window_buffer: 0.95,
            has_images: false,
            modality_routing: false,
        }
    }
}

fn tool_turn(name: &str, input: Value, id: &str, error: bool) -> Vec<Value> {
    vec![
        json!({"role": "assistant", "content": [
            {"type": "tool_use", "id": id, "name": name, "input": input}
        ]}),
        json!({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": id, "content": "x", "is_error": error}
        ]}),
    ]
}

#[test]
fn escalation_keyword_moves_one_configured_tier_up() {
    let case = Case::new(BTreeMap::new());
    let mut input = case.input();
    input.escalation_keyword = true;

    let placed = place("SIMPLE", Cause::HeuristicScorer, &input).unwrap();

    assert_eq!((placed.group.as_str(), placed.escalated), ("m", true));
}

#[test]
fn escalation_never_moves_the_top_tier_down_or_out() {
    let case = Case::new(BTreeMap::new());
    let mut input = case.input();
    input.escalation_keyword = true;

    let placed = place("REASONING", Cause::HeuristicScorer, &input).unwrap();

    assert_eq!(placed.group, "r");
}

#[test]
fn post_rules_apply_in_the_fixed_order_table() {
    let case = Case::new(facts(&[("s", group(1_000_000)), ("m", group(1_000_000))]));
    let mut input = case.input();
    input.escalation_keyword = true;
    input.stalled = true;
    input.plan_floor = Some("COMPLEX");

    let placed = place("SIMPLE", Cause::HeuristicScorer, &input).unwrap();

    // SIMPLE -> MEDIUM (keyword) -> COMPLEX (stall); the floor COMPLEX is already met, so the
    // cause stays the classifier's.
    assert_eq!(placed.group, "c");
    assert_eq!(placed.cause, Cause::HeuristicScorer);
}

#[test]
fn plan_mode_floor_raises_a_lower_tier_and_names_its_cause() {
    let case = Case::new(BTreeMap::new());
    let mut input = case.input();
    input.plan_floor = Some("COMPLEX");

    let placed = place("SIMPLE", Cause::HeuristicScorer, &input).unwrap();

    assert_eq!(
        (placed.group.as_str(), placed.cause),
        ("c", Cause::PlanMode)
    );
}

#[test]
fn context_window_placement_never_picks_a_tier_whose_window_is_too_small() {
    let case = Case::new(facts(&[
        ("s", group(8_000)),
        ("m", group(8_000)),
        ("c", group(200_000)),
        ("r", group(200_000)),
    ]));
    let mut input = case.input();
    input.needed_tokens = Some(50_000);

    let placed = place("SIMPLE", Cause::HeuristicScorer, &input).unwrap();

    assert_eq!(placed.group, "c");
    assert_eq!(placed.context_original_tier.as_deref(), Some("SIMPLE"));
}

#[test]
fn a_group_with_an_unknown_window_is_never_moved_to_on_faith() {
    let unknown = GroupFacts {
        window: None,
        window_unknown: true,
        accepts_images: true,
        healthy: true,
    };
    let case = Case::new(facts(&[
        ("s", group(8_000)),
        ("m", unknown),
        ("c", group(200_000)),
    ]));
    let mut input = case.input();
    input.needed_tokens = Some(50_000);

    let placed = place("SIMPLE", Cause::HeuristicScorer, &input).unwrap();

    assert_eq!(placed.group, "c");
}

#[test]
fn vision_request_moves_up_to_a_tier_that_supports_it() {
    let text_only = GroupFacts {
        accepts_images: false,
        ..group(1_000_000)
    };
    let case = Case::new(facts(&[
        ("s", text_only),
        ("m", text_only),
        ("c", group(1_000_000)),
    ]));
    let mut input = case.input();
    input.has_images = true;
    input.modality_routing = true;

    let placed = place("SIMPLE", Cause::HeuristicScorer, &input).unwrap();

    assert_eq!(
        (placed.group.as_str(), placed.cause),
        ("c", Cause::ModalityEscalation)
    );
}

#[test]
fn images_with_no_capable_group_are_refused_not_sent_to_a_text_only_model() {
    let text_only = GroupFacts {
        accepts_images: false,
        ..group(1_000_000)
    };
    let case = Case::new(facts(&[
        ("s", text_only),
        ("m", text_only),
        ("c", text_only),
        ("r", text_only),
        ("default", text_only),
    ]));
    let mut input = case.input();
    input.has_images = true;
    input.modality_routing = true;

    let refused = place("SIMPLE", Cause::HeuristicScorer, &input);

    assert_eq!(refused, Err(PlaceError::NoImageCapableGroup));
}

#[test]
fn unhealthy_tier_falls_back_per_the_health_rule() {
    let down = GroupFacts {
        healthy: false,
        ..group(1_000_000)
    };
    let case = Case::new(facts(&[("s", down), ("default", group(1_000_000))]));
    let input = case.input();

    let placed = place("SIMPLE", Cause::HeuristicScorer, &input).unwrap();

    assert_eq!(
        (placed.group.as_str(), placed.cause),
        ("default", Cause::HealthDefaultFallback)
    );
}

#[test]
fn an_unhealthy_group_is_replaced_by_a_healthy_peer_of_its_tier() {
    let down = GroupFacts {
        healthy: false,
        ..group(1_000_000)
    };
    let mut case = Case::new(facts(&[("s", down), ("s2", group(1_000_000))]));
    case.pools
        .insert("SIMPLE".to_owned(), vec!["s".to_owned(), "s2".to_owned()]);
    let input = case.input();

    let placed = place("SIMPLE", Cause::HeuristicScorer, &input).unwrap();

    assert_eq!(
        (placed.group.as_str(), placed.cause),
        ("s2", Cause::HealthFailover)
    );
}

#[test]
fn no_floor_and_no_group_goes_to_the_default_target() {
    let mut case = Case::new(BTreeMap::new());
    case.pools.clear();
    let input = case.input();

    let placed = place("SIMPLE", Cause::HeuristicScorer, &input).unwrap();

    assert_eq!(
        (placed.group.as_str(), placed.cause, placed.tier),
        ("default", Cause::DefaultModelFallback, None)
    );
}

#[test]
fn escalation_keyword_and_stall_window_6_threshold_3() {
    let mut messages = vec![json!({"role": "user", "content": "fix it"})];
    for n in 0..3 {
        messages.extend(tool_turn(
            "bash",
            json!({"cmd": "make"}),
            &format!("t{n}"),
            false,
        ));
    }
    assert!(detect_stalled_task(&messages, 6, 3));

    let mut varied = vec![json!({"role": "user", "content": "fix it"})];
    for n in 0..3 {
        varied.extend(tool_turn(
            "bash",
            json!({"cmd": format!("make {n}")}),
            &format!("v{n}"),
            false,
        ));
    }
    assert!(!detect_stalled_task(&varied, 6, 3));

    let mut moved_on = vec![json!({"role": "user", "content": "fix it"})];
    for n in 0..3 {
        moved_on.extend(tool_turn(
            "bash",
            json!({"cmd": "make"}),
            &format!("m{n}"),
            false,
        ));
    }
    moved_on.extend(tool_turn("read", json!({"path": "a"}), "last", false));
    assert!(
        !detect_stalled_task(&moved_on, 6, 3),
        "anchored on the newest call"
    );
}

#[test]
fn repeated_errors_across_different_calls_are_a_stall() {
    let mut messages = vec![json!({"role": "user", "content": "go"})];
    for n in 0..3 {
        messages.extend(tool_turn(
            "bash",
            json!({"cmd": format!("c{n}")}),
            &format!("e{n}"),
            true,
        ));
    }

    assert!(detect_stalled_task(&messages, 6, 3));
}

#[test]
fn reminder_blocks_are_removed_and_surrounding_text_is_kept() {
    let markers = reminder_markers(&cfg());

    let text = strip_reminder_blocks(
        "before <system-reminder>noise</system-reminder> after <system-reminder>unclosed",
        &markers,
    );

    assert_eq!(text, "before after <system-reminder>unclosed");
}

#[test]
fn a_turn_that_is_only_reminders_has_no_human_ask() {
    let markers = reminder_markers(&cfg());
    let messages = vec![
        json!({"role": "user", "content": "real ask"}),
        json!({"role": "user", "content": "<system-reminder>x</system-reminder>"}),
    ];

    assert_eq!(
        human_asks_newest_first(&messages, &markers),
        vec!["real ask"]
    );
    assert!(!newest_turn_is_human_ask(&messages[1..], &markers));
}

#[test]
fn housekeeping_sentinel_reads_only_the_newest_ask() {
    let wording = "You are coming up with a succinct title for a coding session";

    assert!(housekeeping_sentinel(wording, &[]).is_some());
    assert!(housekeeping_sentinel("hello", &[]).is_none());
    assert!(housekeeping_sentinel("my own marker here", &["own marker".to_owned()]).is_some());
}

#[test]
fn plan_mode_is_read_from_the_tool_the_system_text_and_the_tail_but_not_old_history() {
    let markers = reminder_markers(&cfg());
    let with_tool = json!({"tools": [{"function": {"name": "exit_plan_mode"}}]});
    assert!(plan_mode_sentinel(&with_tool, &[], &[], &markers).is_some());

    let system = json!({"messages": [
        {"role": "system", "content": "You are currently running in \"Plan\" mode."}
    ]});
    let messages = system["messages"].as_array().unwrap().clone();
    assert!(plan_mode_sentinel(&json!({}), &messages, &[], &markers).is_some());

    let exited = vec![
        json!({"role": "user", "content": "Plan mode is active"}),
        json!({"role": "assistant", "content": "ok"}),
        json!({"role": "user", "content": "now implement it"}),
    ];
    assert!(plan_mode_sentinel(&json!({}), &exited, &[], &markers).is_none());
}

#[test]
fn max_tokens_from_tier_model_takes_the_smaller_of_the_callers_and_the_tiers_cap() {
    assert_eq!(
        tier_output_cap(MaxTokensFromTier::On, None, Some(8192)),
        Some(8192)
    );
    // A caller cap above the tier cap is lowered to it, one below is kept.
    assert_eq!(
        tier_output_cap(MaxTokensFromTier::On, Some(100_000), Some(8192)),
        Some(8192)
    );
    assert_eq!(
        tier_output_cap(MaxTokensFromTier::On, Some(100), Some(8192)),
        Some(100)
    );
    assert_eq!(
        tier_output_cap(MaxTokensFromTier::Clamp, Some(100_000), Some(8192)),
        Some(8192)
    );
    assert_eq!(
        tier_output_cap(MaxTokensFromTier::Clamp, Some(100), Some(8192)),
        None
    );
    assert_eq!(
        tier_output_cap(MaxTokensFromTier::Off, None, Some(8192)),
        None
    );
    assert_eq!(tier_output_cap(MaxTokensFromTier::On, None, None), None);
}

#[test]
fn a_released_probe_returns_to_cooling_down_with_the_cooldown_over() {
    use litellm_domain::router::health::HealthState;
    use litellm_domain::smart_routing::complexity::breaker::BreakerState;
    let closed = BreakerState::default();
    let (_, permit) = closed.acquire(0);
    let permit = permit.unwrap();
    assert_eq!(
        closed.release(permit),
        closed,
        "a closed breaker is not changed"
    );
    let open = closed.record_failure(permit, true, 1_000, 30_000);
    let (probing, probe) = open.acquire(31_000);
    let probe = probe.unwrap();
    assert_eq!(probing.health, HealthState::Probing);
    let released = probing.release(probe);
    assert_eq!(released.health, HealthState::CoolingDown { until_ms: 0 });
    assert_eq!(released.generation, probing.generation);
    assert!(
        released.acquire(31_000).1.is_some(),
        "the next caller is the probe"
    );
    assert_eq!(
        probing.release(permit),
        probing,
        "a stale permit releases nothing"
    );
}
