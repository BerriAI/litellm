//! Policy rules (plan P9 Task 10, design §8.23.2): matching, ordering, inheritance, conditions, the
//! status machine and pipeline folding. The expected values follow the branches of the reference
//! policy engine (`attachment_registry.py`, `policy_matcher.py`, `policy_resolver.py`,
//! `condition_evaluator.py`, `pipeline_executor.py`).

use std::time::{Duration, Instant};

use litellm_domain::platform::policy::condition::{
    CelFailure, CelRunner, CelVars, Condition, ConditionEvaluator, ConditionInvalid, NoCel,
    validate_condition,
};
use litellm_domain::platform::policy::inherit::{
    InheritanceGraph, PolicyNode, applies, ensure_acyclic, resolve_chain, resolve_guardrails,
};
use litellm_domain::platform::policy::matcher::{Attachment, MatchCtx, PolicyMatcher};
use litellm_domain::platform::policy::pipeline::{
    Action, Flow, Pipeline, PipelineInvalid, PipelineMode, Step, StepOutcome, fold, forwards_data,
    next, validate,
};
use litellm_domain::platform::policy::state::{
    Effect, IllegalTransition, PolicyStatus, transition,
};

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

fn attachment(policy: &str) -> Attachment {
    Attachment {
        policy: policy.to_owned(),
        ..Attachment::default()
    }
}

fn ctx() -> MatchCtx {
    MatchCtx {
        team_alias: Some("healthcare-team".to_owned()),
        team_id: Some("01TEAM".to_owned()),
        key_alias: Some("dev-key-7".to_owned()),
        key_id: Some("01KEY".to_owned()),
        model: Some("gpt-4o".to_owned()),
        tags: strings(&["prod", "eu"]),
        ..MatchCtx::default()
    }
}

fn via(attachment: &Attachment, ctx: &MatchCtx) -> Option<String> {
    PolicyMatcher::matches(attachment, ctx).map(|via| via.0)
}

#[test]
fn matcher_exact_prefix_and_empty_list_semantics() {
    let everyone = attachment("a");
    assert_eq!(via(&everyone, &ctx()).as_deref(), Some("scope:default"));

    let teams = |patterns: &[&str]| Attachment {
        teams: strings(patterns),
        ..attachment("a")
    };
    assert!(via(&teams(&["healthcare-team"]), &ctx()).is_some());
    assert!(via(&teams(&["health*"]), &ctx()).is_some());
    assert!(via(&teams(&["*"]), &ctx()).is_some());
    assert!(
        via(&teams(&["healthcare"]), &ctx()).is_none(),
        "exact means exact"
    );
    assert!(via(&teams(&["other-*", "healthcare-team"]), &ctx()).is_some());

    let keys = Attachment {
        keys: strings(&["dev-key-*"]),
        ..attachment("a")
    };
    assert_eq!(via(&keys, &ctx()).as_deref(), Some("key:dev-key-7"));
    let models = Attachment {
        models: strings(&["gpt-*"]),
        ..attachment("a")
    };
    assert_eq!(via(&models, &ctx()).as_deref(), Some("model:gpt-4o"));
    let all_three = Attachment {
        teams: strings(&["healthcare-team"]),
        keys: strings(&["dev-key-*"]),
        models: strings(&["gpt-*"]),
        ..attachment("a")
    };
    assert_eq!(
        via(&all_three, &ctx()).as_deref(),
        Some("team:healthcare-team+key:dev-key-7+model:gpt-4o")
    );
    let one_missing = Attachment {
        models: strings(&["claude-*"]),
        ..all_three.clone()
    };
    assert!(
        via(&one_missing, &ctx()).is_none(),
        "every named dimension must match"
    );

    let nameless = MatchCtx {
        team_alias: None,
        model: None,
        ..ctx()
    };
    assert!(via(&teams(&["healthcare-team"]), &nameless).is_none());
    assert!(
        via(&teams(&["*"]), &nameless).is_some(),
        "only a literal * matches no value"
    );
    assert!(via(&teams(&["health*"]), &nameless).is_none());
    assert!(via(&models, &nameless).is_none());
    let global = Attachment {
        global: true,
        teams: strings(&["never-matches"]),
        ..attachment("g")
    };
    assert_eq!(via(&global, &nameless).as_deref(), Some("scope:*"));
}

#[test]
fn tags_empty_means_no_check_nonempty_needs_one_hit() {
    let tagged = |tags: &[&str]| Attachment {
        tags: strings(tags),
        ..attachment("a")
    };
    assert!(via(&tagged(&[]), &ctx()).is_some());
    assert_eq!(via(&tagged(&["eu"]), &ctx()).as_deref(), Some("tag:eu"));
    assert_eq!(
        via(&tagged(&["x", "pr*"]), &ctx()).as_deref(),
        Some("tag:prod")
    );
    assert!(via(&tagged(&["staging"]), &ctx()).is_none());
    let untagged = MatchCtx {
        tags: Vec::new(),
        ..ctx()
    };
    assert!(
        via(&tagged(&["eu"]), &untagged).is_none(),
        "a tag attachment needs a tag"
    );
    assert!(via(&tagged(&["*"]), &untagged).is_none());
    assert!(via(&tagged(&[]), &untagged).is_some());
}

#[test]
fn id_prefix_matches_by_id_and_survives_alias_rename() {
    let by_id = Attachment {
        teams: strings(&["id:01TEAM"]),
        keys: strings(&["id:01KEY"]),
        ..attachment("a")
    };
    assert!(via(&by_id, &ctx()).is_some());
    let renamed = MatchCtx {
        team_alias: Some("renamed-team".to_owned()),
        key_alias: Some("renamed-key".to_owned()),
        ..ctx()
    };
    assert_eq!(
        via(&by_id, &renamed).as_deref(),
        Some("team:renamed-team+key:renamed-key")
    );
    let other = MatchCtx {
        team_id: Some("01OTHER".to_owned()),
        ..ctx()
    };
    assert!(via(&by_id, &other).is_none());
    let no_id = MatchCtx {
        team_id: None,
        ..ctx()
    };
    assert!(via(&by_id, &no_id).is_none());
    let alias_pattern_vs_id = Attachment {
        teams: strings(&["01TEAM"]),
        ..attachment("a")
    };
    assert!(
        via(&alias_pattern_vs_id, &ctx()).is_none(),
        "a bare pattern is not an id"
    );
}

fn select(attachments: &[Attachment]) -> Vec<(String, String)> {
    PolicyMatcher::select(attachments, &ctx(), |_| true)
        .into_iter()
        .map(|m| (m.attachment.policy, m.via.0))
        .collect()
}

#[test]
fn ordering_priority_then_specificity_then_dimension_count() {
    let global = Attachment {
        global: true,
        ..attachment("global")
    };
    let team = Attachment {
        teams: strings(&["healthcare-team"]),
        ..attachment("team")
    };
    let key = Attachment {
        keys: strings(&["dev-key-*"]),
        ..attachment("key")
    };
    let tag = Attachment {
        tags: strings(&["eu"]),
        ..attachment("tag")
    };
    let model = Attachment {
        models: strings(&["gpt-*"]),
        ..attachment("model")
    };
    let team_and_key = Attachment {
        teams: strings(&["healthcare-team"]),
        keys: strings(&["dev-key-*"]),
        ..attachment("team-and-key")
    };
    let names = |attachments: &[Attachment]| -> Vec<String> {
        select(attachments)
            .into_iter()
            .map(|(name, _)| name)
            .collect()
    };
    assert_eq!(
        names(&[
            model.clone(),
            tag.clone(),
            team_and_key.clone(),
            key.clone(),
            team.clone(),
            global.clone()
        ]),
        ["global", "team", "key", "team-and-key", "tag", "model"],
        "global, then by the most specific dimension, then by how many dimensions"
    );
    let first = Attachment {
        priority: Some(5),
        ..model.clone()
    };
    let second = Attachment {
        priority: Some(10),
        ..global.clone()
    };
    assert_eq!(
        names(&[global.clone(), second.clone(), first.clone(), team.clone()]),
        ["model", "global", "team"],
        "a priority puts an attachment first, lowest first, ahead of the others"
    );
    let negative = Attachment {
        priority: Some(-1),
        ..team.clone()
    };
    assert_eq!(names(&[first, negative])[0], "team");
}

#[test]
fn dedup_keeps_first_occurrence() {
    let broad = Attachment {
        global: true,
        ..attachment("shared")
    };
    let narrow = Attachment {
        models: strings(&["gpt-*"]),
        ..attachment("shared")
    };
    let other = Attachment {
        teams: strings(&["healthcare-team"]),
        ..attachment("other")
    };
    let picked = select(&[narrow, other, broad]);
    assert_eq!(
        picked,
        [
            ("shared".to_owned(), "scope:*".to_owned()),
            ("other".to_owned(), "team:healthcare-team".to_owned()),
        ],
        "one entry per policy, at the place its broadest attachment sorts to, and the reason of that attachment"
    );
}

#[test]
fn default_attachment_applies_only_without_non_default_hits() {
    let default = Attachment {
        is_default: true,
        global: true,
        ..attachment("fallback")
    };
    let team = Attachment {
        teams: strings(&["healthcare-team"]),
        ..attachment("team")
    };
    let elsewhere = Attachment {
        teams: strings(&["other-team"]),
        ..attachment("elsewhere")
    };
    assert_eq!(
        select(&[default.clone(), elsewhere.clone()]),
        [("fallback".to_owned(), "default:scope:*".to_owned())]
    );
    assert_eq!(
        select(&[default.clone(), team.clone()]),
        [("team".to_owned(), "team:healthcare-team".to_owned())]
    );
    let dropped = PolicyMatcher::select(&[default, team], &ctx(), |name| name != "team");
    assert_eq!(
        dropped
            .iter()
            .map(|m| m.attachment.policy.as_str())
            .collect::<Vec<_>>(),
        ["fallback"],
        "an attachment whose policy does not apply is dropped before defaults are considered"
    );
}

fn node(inherit: Option<&str>, add: &[&str], remove: &[&str]) -> PolicyNode {
    PolicyNode {
        inherit: inherit.map(str::to_owned),
        add: strings(add),
        remove: strings(remove),
        condition: None,
    }
}

fn graph(entries: &[(&str, PolicyNode)]) -> InheritanceGraph {
    entries
        .iter()
        .map(|(name, node)| ((*name).to_owned(), node.clone()))
        .collect()
}

#[test]
fn inheritance_applies_add_then_remove_root_to_leaf() {
    let g = graph(&[
        ("root", node(None, &["pii", "toxicity"], &[])),
        ("mid", node(Some("root"), &["secrets"], &["toxicity"])),
        (
            "leaf",
            node(Some("mid"), &["toxicity", "pii-strict"], &["pii"]),
        ),
    ]);
    assert_eq!(resolve_chain(&g, "leaf"), ["root", "mid", "leaf"]);
    let resolved = resolve_guardrails(&g, "leaf", &ctx(), &NoCel).unwrap();
    assert_eq!(
        resolved
            .guardrails
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["pii-strict", "secrets", "toxicity"],
        "toxicity is removed by mid and added back by leaf; pii is removed by leaf"
    );
    let same_layer = graph(&[("p", node(None, &["x"], &["x"]))]);
    assert!(
        resolve_guardrails(&same_layer, "p", &ctx(), &NoCel)
            .unwrap()
            .guardrails
            .is_empty()
    );
    assert!(resolve_chain(&g, "missing").is_empty());
    let orphan = graph(&[("child", node(Some("gone"), &["x"], &[]))]);
    assert_eq!(resolve_chain(&orphan, "child"), ["child"]);
}

#[test]
fn inheritance_skips_layers_whose_condition_fails() {
    let mut conditional = node(None, &["gpt-only"], &[]);
    conditional.condition = Some(Condition {
        model: Some(strings(&["claude-.*"])),
        cel: None,
    });
    let g = graph(&[
        ("base", conditional),
        ("child", node(Some("base"), &["always"], &[])),
    ]);
    let resolved = resolve_guardrails(&g, "child", &ctx(), &NoCel).unwrap();
    assert_eq!(
        resolved
            .guardrails
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["always"],
        "the child keeps working when an ancestor's condition misses"
    );
    assert!(applies(&g, "child", &ctx(), &NoCel).unwrap());
    let only_conditional = graph(&[("base", g["base"].clone())]);
    assert!(!applies(&only_conditional, "base", &ctx(), &NoCel).unwrap());
    assert!(!applies(&g, "missing", &ctx(), &NoCel).unwrap());
    let claude = MatchCtx {
        model: Some("claude-3".to_owned()),
        ..ctx()
    };
    assert!(
        resolve_guardrails(&g, "child", &claude, &NoCel)
            .unwrap()
            .guardrails
            .contains("gpt-only")
    );
}

#[test]
fn cycle_is_rejected_at_write_and_empty_at_runtime() {
    let g = graph(&[
        ("a", node(Some("b"), &["x"], &[])),
        ("b", node(Some("c"), &[], &[])),
        ("c", node(Some("a"), &[], &[])),
        ("self", node(Some("self"), &["y"], &[])),
        ("fine", node(Some("c"), &[], &[])),
    ]);
    for name in ["a", "b", "c", "self", "fine"] {
        assert!(ensure_acyclic(&g, name).is_err(), "{name}");
        assert!(resolve_chain(&g, name).is_empty(), "{name}");
        assert!(
            resolve_guardrails(&g, name, &ctx(), &NoCel)
                .unwrap()
                .guardrails
                .is_empty()
        );
    }
    let tree = graph(&[
        ("root", node(None, &[], &[])),
        ("leaf", node(Some("root"), &[], &[])),
    ]);
    assert!(ensure_acyclic(&tree, "leaf").is_ok());
}

fn model_condition(patterns: &[&str]) -> Condition {
    Condition {
        model: Some(strings(patterns)),
        cel: None,
    }
}

fn holds(condition: &Condition, model: Option<&str>) -> bool {
    let ctx = MatchCtx {
        model: model.map(str::to_owned),
        ..MatchCtx::default()
    };
    ConditionEvaluator::eval(condition, &ctx, &NoCel).unwrap()
}

#[test]
fn condition_model_exact_then_fullmatch_then_literal_on_bad_regex() {
    assert!(holds(&model_condition(&["gpt-4"]), Some("gpt-4")));
    assert!(holds(&model_condition(&["gpt-4.*"]), Some("gpt-4-turbo")));
    assert!(
        !holds(&model_condition(&["gpt-4"]), Some("gpt-4-turbo")),
        "a pattern must cover the whole name"
    );
    assert!(!holds(&model_condition(&["gpt"]), Some("gpt-4")));
    assert!(holds(&model_condition(&["a", "b|gpt-4o"]), Some("gpt-4o")));
    assert!(
        holds(&model_condition(&["gpt-4(", "gpt-4("]), Some("gpt-4(")),
        "a broken regex is the literal text"
    );
    assert!(!holds(&model_condition(&["gpt-4("]), Some("gpt-4")));
    assert!(
        !holds(&model_condition(&["gpt-4"]), None),
        "no model never matches a model condition"
    );
    assert!(
        holds(&Condition::default(), None),
        "no condition always holds"
    );
    assert!(holds(&model_condition(&["a|b"]), Some("b")));
    assert!(!holds(&model_condition(&["a|b"]), Some("ab")));
}

#[test]
fn python_only_regex_constructs_are_rejected_at_write() {
    for pattern in [
        r"(a)\1",
        r"(?P<x>a)(?P=x)",
        r"a(?=b)",
        r"a(?!b)",
        r"(?<=a)b",
        r"(?<!a)b",
        r"(a)\g<1>",
    ] {
        assert!(
            matches!(
                validate_condition(&model_condition(&[pattern])),
                Err(ConditionInvalid::PythonOnlyRegex(_))
            ),
            "{pattern}"
        );
    }
    for pattern in [
        r"gpt-4.*",
        r"a\\1",
        r"\(\?=x\)",
        r"(?:a|b)+",
        r"(?i)gpt",
        r"gpt-4(",
        r"[a-z]{2,3}",
    ] {
        assert_eq!(
            validate_condition(&model_condition(&[pattern])),
            Ok(()),
            "{pattern}"
        );
    }
}

#[test]
fn regex_is_linear_time_on_pathological_input() {
    let started = Instant::now();
    let input = format!("{}!", "a".repeat(10_000));
    assert!(!holds(&model_condition(&["(a+)+$"]), Some(&input)));
    assert!(!holds(&model_condition(&["(a|aa)+b"]), Some(&input)));
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "{:?}",
        started.elapsed()
    );
}

struct Always(bool);

impl CelRunner for Always {
    fn eval(&self, _: &str, vars: &CelVars<'_>) -> Result<bool, CelFailure> {
        assert_eq!(vars.team, Some("healthcare-team"));
        assert_eq!(vars.model, Some("gpt-4o"));
        assert_eq!(vars.tags, ["prod", "eu"]);
        Ok(self.0)
    }
}

#[test]
fn a_cel_condition_needs_the_runner_and_never_decides_by_failing_open() {
    let both = Condition {
        model: Some(strings(&["gpt-.*"])),
        cel: Some("'eu' in tags".to_owned()),
    };
    assert_eq!(
        ConditionEvaluator::eval(&both, &ctx(), &Always(true)),
        Ok(true)
    );
    assert_eq!(
        ConditionEvaluator::eval(&both, &ctx(), &Always(false)),
        Ok(false)
    );
    let no_model = MatchCtx {
        model: Some("claude".to_owned()),
        ..ctx()
    };
    assert_eq!(
        ConditionEvaluator::eval(&both, &no_model, &Always(true)),
        Ok(false),
        "the model condition is judged first and the runner is not asked"
    );
    assert!(
        ConditionEvaluator::eval(&both, &ctx(), &NoCel).is_err(),
        "without an evaluator a CEL condition is an error, not false"
    );
    let g = graph(&[(
        "p",
        PolicyNode {
            condition: Some(both),
            add: strings(&["x"]),
            ..PolicyNode::default()
        },
    )]);
    assert!(resolve_guardrails(&g, "p", &ctx(), &NoCel).is_err());
    assert!(applies(&g, "p", &ctx(), &NoCel).is_err());
}

fn cel(source: &str) -> Result<(), ConditionInvalid> {
    validate_condition(&Condition {
        model: None,
        cel: Some(source.to_owned()),
    })
}

#[test]
fn cel_condition_over_cost_budget_is_rejected_at_write() {
    assert_eq!(cel("model.startsWith('gpt') && 'eu' in tags"), Ok(()));
    assert_eq!(cel("tags.exists(t, t == 'eu')"), Ok(()));
    assert_eq!(
        cel("tags.all(a, tags.exists(b, a == b))"),
        Ok(()),
        "two levels are inside the budget"
    );
    assert!(matches!(
        cel("tags.all(a, tags.all(b, tags.all(c, a == c || b == c)))"),
        Err(ConditionInvalid::CelCost { .. })
    ));
    assert!(matches!(
        cel("tags.all(a, tags.all(b, tags.all(c, tags.all(d, a == d))))"),
        Err(ConditionInvalid::CelCost { .. })
    ));
    assert!(matches!(
        cel("model.startsWith("),
        Err(ConditionInvalid::CelParse)
    ));
    assert!(
        matches!(cel("secret == 'x'"), Err(ConditionInvalid::CelUnknownName(name)) if name == "secret")
    );
    assert!(
        matches!(cel("shell('ls') == ''"), Err(ConditionInvalid::CelUnknownName(name)) if name == "shell")
    );
    assert!(matches!(
        cel(&format!("model == '{}'", "x".repeat(5000))),
        Err(ConditionInvalid::CelTooLarge)
    ));
    let deep = format!("{}1{}", "[".repeat(40), "]".repeat(40));
    assert_eq!(cel(&deep), Err(ConditionInvalid::CelTooDeep));
    let many = (0..300)
        .map(|n| format!("model == 'm{n}'"))
        .collect::<Vec<_>>()
        .join(" || ");
    assert!(cel(&many).is_err(), "too many nodes");
    assert_eq!(
        cel("request.metadata.tier == 'gold' && org == 'acme' && route == '/v1/chat/completions'"),
        Ok(())
    );
}

#[test]
fn state_machine_allows_exactly_the_three_transitions() {
    use PolicyStatus::{Draft, Production, Published};
    let all = [Draft, Published, Production];
    let allowed: Vec<(PolicyStatus, PolicyStatus, Effect)> = vec![
        (Draft, Published, Effect::None),
        (Published, Production, Effect::DemoteCurrentProduction),
        (Production, Published, Effect::None),
    ];
    for from in all {
        for to in all {
            let expected = allowed.iter().find(|(f, t, _)| *f == from && *t == to);
            match expected {
                Some((_, _, effect)) => {
                    assert_eq!(transition(from, to), Ok(*effect), "{from:?} {to:?}")
                }
                None => assert_eq!(
                    transition(from, to),
                    Err(IllegalTransition { from, to }),
                    "{from:?} {to:?}"
                ),
            }
        }
    }
    assert_eq!("production".parse::<PolicyStatus>().unwrap(), Production);
    assert_eq!(Draft.as_str(), "draft");
    assert!("archived".parse::<PolicyStatus>().is_err());
}

fn step(guardrail: &str) -> Step {
    Step {
        guardrail: guardrail.to_owned(),
        on_pass: Action::Allow,
        on_fail: Action::Block,
        on_error: None,
        pass_data: false,
        modify_response_message: None,
    }
}

#[test]
fn pipeline_defaults_on_error_to_on_fail() {
    let mut s = step("g");
    assert_eq!(next(&s, StepOutcome::Error), Flow::Block);
    s.on_fail = Action::Next;
    assert_eq!(next(&s, StepOutcome::Error), Flow::Next);
    s.on_error = Some(Action::Allow);
    assert_eq!(next(&s, StepOutcome::Error), Flow::Allow);
    assert_eq!(
        next(&s, StepOutcome::Fail),
        Flow::Next,
        "on_error does not change a policy failure"
    );
    assert_eq!(next(&s, StepOutcome::Pass), Flow::Allow);
    s.on_pass = Action::Next;
    assert_eq!(
        next(&s, StepOutcome::Skip),
        Flow::Next,
        "a skip moves on whatever the actions say"
    );
    let blocking = Step {
        on_pass: Action::Block,
        on_fail: Action::Block,
        on_error: Some(Action::Block),
        ..step("g")
    };
    assert_eq!(next(&blocking, StepOutcome::Skip), Flow::Next);
}

#[test]
fn pipeline_stops_at_first_allow_block_or_modify() {
    let go_on = |name: &str| Step {
        on_pass: Action::Next,
        on_fail: Action::Next,
        ..step(name)
    };
    let steps = vec![
        go_on("a"),
        Step {
            on_fail: Action::ModifyResponse,
            modify_response_message: Some("not allowed".to_owned()),
            ..go_on("b")
        },
        step("c"),
    ];
    assert_eq!(
        fold(
            &steps,
            &[StepOutcome::Pass, StepOutcome::Fail, StepOutcome::Fail]
        ),
        Flow::ModifyResponse(Some("not allowed".to_owned()))
    );
    assert_eq!(
        fold(
            &steps,
            &[StepOutcome::Pass, StepOutcome::Pass, StepOutcome::Fail]
        ),
        Flow::Block
    );
    assert_eq!(
        fold(
            &steps,
            &[StepOutcome::Pass, StepOutcome::Pass, StepOutcome::Pass]
        ),
        Flow::Allow
    );
    assert_eq!(
        fold(
            &steps,
            &[StepOutcome::Fail, StepOutcome::Fail, StepOutcome::Fail]
        ),
        Flow::ModifyResponse(Some("not allowed".to_owned())),
        "a failing first step goes on, the second one modifies"
    );
    let bare = Step {
        on_fail: Action::ModifyResponse,
        ..step("m")
    };
    assert_eq!(next(&bare, StepOutcome::Fail), Flow::ModifyResponse(None));
}

#[test]
fn pipeline_runs_to_end_means_allow() {
    let go_on = Step {
        on_pass: Action::Next,
        on_fail: Action::Next,
        ..step("a")
    };
    assert_eq!(
        fold(
            &[go_on.clone(), go_on.clone()],
            &[StepOutcome::Pass, StepOutcome::Fail]
        ),
        Flow::Allow
    );
    assert_eq!(fold(&[], &[]), Flow::Allow);
    assert_eq!(
        fold(&[go_on], &[]),
        Flow::Allow,
        "steps with no outcome did not run"
    );
}

#[test]
fn a_pipeline_is_checked_when_written_and_forwards_data_by_mode() {
    let valid = Pipeline {
        mode: PipelineMode::PreCall,
        steps: vec![step("a")],
    };
    assert_eq!(validate(&valid), Ok(()));
    assert_eq!(
        validate(&Pipeline {
            steps: Vec::new(),
            ..valid.clone()
        }),
        Err(PipelineInvalid::NoSteps)
    );
    assert_eq!(
        validate(&Pipeline {
            steps: vec![step("a"), step("  ")],
            ..valid.clone()
        }),
        Err(PipelineInvalid::GuardrailName)
    );
    assert_eq!(
        validate(&Pipeline {
            steps: (0..51).map(|n| step(&format!("g{n}"))).collect(),
            ..valid.clone()
        }),
        Err(PipelineInvalid::TooManySteps)
    );
    let plain = step("a");
    let forwarding = Step {
        pass_data: true,
        ..step("a")
    };
    assert!(!forwards_data(&plain, PipelineMode::PreCall));
    assert!(forwards_data(&forwarding, PipelineMode::PreCall));
    assert!(
        forwards_data(&plain, PipelineMode::PostCall),
        "a post-call step always forwards"
    );
    assert_eq!(
        "pre_call".parse::<PipelineMode>().unwrap(),
        PipelineMode::PreCall
    );
    assert_eq!(
        "modify_response".parse::<Action>().unwrap(),
        Action::ModifyResponse
    );
    assert!("explode".parse::<Action>().is_err());
}

#[test]
fn stored_condition_reads_one_model_or_a_list_and_refuses_unknown_keys() {
    use litellm_domain::platform::policy::wire::parse_condition;
    use serde_json::json;

    assert_eq!(
        parse_condition(&json!({ "model": "gpt-4o" })).unwrap(),
        Condition {
            model: Some(strings(&["gpt-4o"])),
            cel: None
        }
    );
    assert_eq!(
        parse_condition(&json!({ "model": ["a", "b.*"], "cel": "model == 'a'" })).unwrap(),
        Condition {
            model: Some(strings(&["a", "b.*"])),
            cel: Some("model == 'a'".to_owned())
        }
    );
    for bad in [
        json!({ "models": ["a"] }),
        json!({ "model": 7 }),
        json!({ "cel": ["x"] }),
        json!("gpt-4o"),
    ] {
        assert!(parse_condition(&bad).is_err(), "{bad}");
    }
}

#[test]
fn stored_pipeline_takes_the_documented_step_defaults_and_refuses_unknown_names() {
    use litellm_domain::platform::policy::wire::parse_pipeline;
    use serde_json::json;

    let parsed = parse_pipeline(&json!({
        "mode": "post_call",
        "steps": [
            { "guardrail": "pii" },
            {
                "guardrail": "tone",
                "on_pass": "next",
                "on_fail": "modify_response",
                "on_error": "allow",
                "pass_data": true,
                "modify_response_message": "blocked"
            }
        ]
    }))
    .unwrap();
    assert_eq!(parsed.mode, PipelineMode::PostCall);
    assert_eq!(
        parsed.steps,
        vec![
            Step {
                guardrail: "pii".to_owned(),
                on_pass: Action::Allow,
                on_fail: Action::Block,
                on_error: None,
                pass_data: false,
                modify_response_message: None,
            },
            Step {
                guardrail: "tone".to_owned(),
                on_pass: Action::Next,
                on_fail: Action::ModifyResponse,
                on_error: Some(Action::Allow),
                pass_data: true,
                modify_response_message: Some("blocked".to_owned()),
            }
        ]
    );
    for bad in [
        json!({ "mode": "sideways", "steps": [] }),
        json!({ "mode": "pre_call" }),
        json!({ "mode": "pre_call", "steps": [{ "guardrail": "g", "on_pass": "explode" }] }),
        json!({ "mode": "pre_call", "steps": [{ "guardrail": "g", "extra": 1 }] }),
    ] {
        assert!(parse_pipeline(&bad).is_err(), "{bad}");
    }
}

#[test]
fn a_request_entry_is_a_version_only_as_policy_prefix_plus_a_uuid() {
    use litellm_domain::platform::policy::wire::{
        RequestedPolicy, parse_requested, valid_policy_name,
    };

    let uuid = "0192f3a4-7b1c-7d2e-8f3a-4b5c6d7e8f90";
    let RequestedPolicy::Version(id) = parse_requested(&format!("policy_{uuid}")) else {
        panic!("a prefixed uuid names a version");
    };
    let bytes = id.ulid().to_bytes();
    assert_eq!(
        bytes.iter().map(|b| format!("{b:02x}")).collect::<String>(),
        uuid.replace('-', "")
    );
    for name in [
        "baseline",
        "policy_",
        "policy_not-a-uuid",
        "Policy_0192f3a4-7b1c-7d2e-8f3a-4b5c6d7e8f90",
    ] {
        assert_eq!(
            parse_requested(name),
            RequestedPolicy::Named(name.to_owned()),
            "{name}"
        );
    }
    assert!(valid_policy_name("hipaa-baseline"));
    for bad in ["", "has space", "tab\tname", "naïve", &"x".repeat(129)] {
        assert!(!valid_policy_name(bad), "{bad}");
    }
}
