use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::str::FromStr;
use std::time::Duration;

use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::{
    DEFAULT_TIMEOUT, DriverFailure, FailurePolicy, FailurePolicyError, GuardrailStatus,
    GuardrailUnavailable, OnFail, fold_failure,
};
use litellm_domain::guardrails::input::{
    Direction, GuardrailInput, Message, OnOversize, OversizeOutcome, Role, ScanScope, TextPath,
    TextRef, apply_oversize,
};
use litellm_domain::guardrails::mounts::{
    MountCandidate, MountCandidates, MountSource, RequestGuardrailFields, ResolveOptions,
    TeamGuardrailFlags, first_route, may_modify, order, resolve,
};
use litellm_domain::guardrails::stream::{StreamPolicy, StreamPolicyError, StreamScope};
use litellm_domain::guardrails::verdict::{
    Detection, DetectionLabel, EditError, EntityCount, GuardrailEdits, LabelError,
    MAX_EDITED_TEXT_BYTES, Score, TextEdit, Verdict,
};
use litellm_domain::ids::{GuardrailId, ModelGroupId};
use ulid::Ulid;

fn gid(n: u64) -> GuardrailId {
    GuardrailId::new(Ulid::from_parts(n, u128::from(n)))
}

fn group(n: u64) -> ModelGroupId {
    ModelGroupId::new(Ulid::from_parts(n, u128::from(n)))
}

fn path(p: &str) -> TextPath {
    TextPath::new(p)
}

fn input_with(texts: &[(&str, &str)]) -> GuardrailInput {
    GuardrailInput {
        direction: Direction::Request,
        texts: texts
            .iter()
            .map(|(p, t)| TextRef {
                path: path(p),
                text: (*t).to_owned(),
            })
            .collect(),
        images: Vec::new(),
        unscannable: Vec::new(),
        tools: Vec::new(),
        tool_calls: Vec::new(),
        structured_messages: None,
        mcp: None,
        model: group(1),
        stream_holdback_chars: None,
    }
}

fn edit(p: &str, replacement: &str) -> TextEdit {
    TextEdit {
        path: path(p),
        span: None,
        replacement: replacement.to_owned(),
    }
}

fn cand(id: u64, source: MountSource) -> MountCandidate {
    MountCandidate {
        guardrail: gid(id),
        source,
        priority: 0,
        run_in_parallel: false,
        scan_raw_request: false,
    }
}

fn candidates(items: Vec<MountCandidate>) -> MountCandidates {
    MountCandidates { items }
}

fn ids(set: &litellm_domain::guardrails::mounts::FrozenGuardrailSet) -> Vec<GuardrailId> {
    set.members().iter().map(|m| m.guardrail).collect()
}

#[test]
fn mode_names_are_the_eight_design_names() {
    let names: Vec<&str> = Mode::ALL.iter().map(Mode::name).collect();
    assert_eq!(
        names,
        [
            "pre_call",
            "post_call",
            "during_call",
            "logging_only",
            "pre_mcp_call",
            "during_mcp_call",
            "post_mcp_call",
            "realtime_input_transcription",
        ]
    );
    for mode in Mode::ALL {
        assert_eq!(Mode::from_str(mode.name()).unwrap(), mode);
    }
    assert!(Mode::from_str("streaming").is_err());
}

#[test]
fn edits_cannot_write_positions_absent_from_input() {
    let input = input_with(&[("m/0", "hello"), ("m/1", "world")]);
    let appended = GuardrailEdits {
        texts: vec![edit("m/2", "injected")],
        ..GuardrailEdits::default()
    };
    assert_eq!(
        appended.apply(&input),
        Err(EditError::UnknownPosition(path("m/2")))
    );

    let valid = GuardrailEdits {
        texts: vec![
            edit("m/1", "WORLD"),
            TextEdit {
                path: path("m/0"),
                span: Some(1..3),
                replacement: "EY".to_owned(),
            },
        ],
        ..GuardrailEdits::default()
    };
    let applied = valid.apply(&input).unwrap();
    let texts: Vec<(&str, &str)> = applied
        .texts
        .iter()
        .map(|t| (t.path.as_str(), t.text.as_str()))
        .collect();
    assert_eq!(texts, [("m/1", "WORLD"), ("m/0", "hEYlo")]);
}

#[test]
fn edits_reject_bad_spans_overlong_text_and_duplicates() {
    let input = input_with(&[("m/0", "h\u{00E9}llo")]);
    let span = |range: std::ops::Range<usize>| GuardrailEdits {
        texts: vec![TextEdit {
            path: path("m/0"),
            span: Some(range),
            replacement: "x".to_owned(),
        }],
        ..GuardrailEdits::default()
    };
    assert_eq!(
        span(0..99).apply(&input),
        Err(EditError::SpanOutOfBounds(path("m/0")))
    );
    assert_eq!(
        span(2..3).apply(&input),
        Err(EditError::SpanOutOfBounds(path("m/0")))
    );
    assert_eq!(
        span(std::ops::Range { start: 4, end: 2 }).apply(&input),
        Err(EditError::SpanOutOfBounds(path("m/0")))
    );
    assert_eq!(
        span(99..100).apply(&input),
        Err(EditError::SpanOutOfBounds(path("m/0")))
    );
    assert!(span(1..3).apply(&input).is_ok());

    let boundary = GuardrailEdits {
        texts: vec![edit("m/0", &"a".repeat(MAX_EDITED_TEXT_BYTES))],
        ..GuardrailEdits::default()
    };
    assert!(boundary.apply(&input).is_ok());
    let over = GuardrailEdits {
        texts: vec![edit("m/0", &"a".repeat(MAX_EDITED_TEXT_BYTES + 1))],
        ..GuardrailEdits::default()
    };
    assert_eq!(
        over.apply(&input),
        Err(EditError::TooLong {
            path: path("m/0"),
            bytes: MAX_EDITED_TEXT_BYTES + 1
        })
    );
    let spliced_over = GuardrailEdits {
        texts: vec![TextEdit {
            path: path("m/0"),
            span: Some(0..1),
            replacement: "a".repeat(MAX_EDITED_TEXT_BYTES),
        }],
        ..GuardrailEdits::default()
    };
    assert!(matches!(
        spliced_over.apply(&input),
        Err(EditError::TooLong { .. })
    ));

    let duplicate = GuardrailEdits {
        texts: vec![edit("m/0", "a"), edit("m/0", "b")],
        ..GuardrailEdits::default()
    };
    assert_eq!(
        duplicate.apply(&input),
        Err(EditError::DuplicatePosition(path("m/0")))
    );
}

#[test]
fn edits_cannot_change_model_or_metadata() {
    let input = input_with(&[("m/0", "hello")]);
    for target in [input.model, group(2)] {
        let edits = GuardrailEdits {
            model: Some(target),
            ..GuardrailEdits::default()
        };
        assert_eq!(edits.apply(&input), Err(EditError::ModelChange));
    }
    let edits = GuardrailEdits {
        texts: vec![edit("m/0", "ok")],
        metadata: BTreeMap::from([("tenant".to_owned(), "other".to_owned())]),
        ..GuardrailEdits::default()
    };
    assert_eq!(edits.apply(&input), Err(EditError::MetadataChange));
    assert_eq!(
        GuardrailEdits::default().apply(&input).unwrap().texts,
        Vec::new()
    );
}

#[test]
fn detection_type_has_no_raw_text_field() {
    let detection = Detection {
        categories: vec![DetectionLabel::new("hate/threatening").unwrap()],
        score: Score::new(0.5),
        entities: vec![EntityCount {
            entity_type: DetectionLabel::new("us_ssn").unwrap(),
            count: 2,
        }],
    };
    let Detection {
        categories,
        score,
        entities,
    } = detection;
    assert_eq!(categories.len(), 1);
    assert_eq!(score.map(|s| s.get()), Some(0.5));
    assert_eq!(entities[0].count, 2);

    assert_eq!(DetectionLabel::new(""), Err(LabelError::Length));
    assert_eq!(
        DetectionLabel::new(&"a".repeat(65)),
        Err(LabelError::Length)
    );
    assert_eq!(
        DetectionLabel::new(&"a".repeat(64)).unwrap().as_str().len(),
        64
    );
    for raw in ["my password is hunter2!", "AKIA\nXYZ", "k=v", "caf\u{00E9}"] {
        assert_eq!(DetectionLabel::new(raw), Err(LabelError::Charset), "{raw}");
    }
    assert!(Score::new(f32::NAN).is_none());
    assert!(Score::new(1.01).is_none());
    assert!(Score::new(-0.01).is_none());
    assert!(Score::new(0.0).is_some() && Score::new(1.0).is_some());
}

#[test]
fn fold_unreachable_closed_is_503_closed() {
    let policy = FailurePolicy::default();
    let (outcome, status) = fold_failure(DriverFailure::Unreachable, &policy);
    assert_eq!(
        outcome,
        Err(GuardrailUnavailable {
            cause: DriverFailure::Unreachable
        })
    );
    assert_eq!(status, GuardrailStatus::FailedClosed);
    assert_eq!(GuardrailUnavailable::STATUS, 503);
    assert_eq!(GuardrailUnavailable::CODE, "guardrail_unavailable");
}

#[test]
fn fold_error_open_is_allow_failed_open() {
    let policy =
        FailurePolicy::new(OnFail::Closed, OnFail::Open, Duration::from_secs(3), 0).unwrap();
    let (outcome, status) = fold_failure(DriverFailure::Error, &policy);
    assert_eq!(outcome, Ok(Verdict::Allow));
    assert_eq!(status, GuardrailStatus::FailedOpen);

    let (outcome, status) = fold_failure(DriverFailure::Unreachable, &policy);
    assert!(outcome.is_err(), "on_unreachable stays closed");
    assert_eq!(status, GuardrailStatus::FailedClosed);

    let reversed =
        FailurePolicy::new(OnFail::Open, OnFail::Closed, Duration::from_secs(3), 0).unwrap();
    assert_eq!(
        fold_failure(DriverFailure::Unreachable, &reversed).1,
        GuardrailStatus::FailedOpen
    );
    assert_eq!(
        fold_failure(DriverFailure::Error, &reversed).1,
        GuardrailStatus::FailedClosed
    );
}

#[test]
fn forced_closed_ignores_fail_open() {
    let open = FailurePolicy::new(OnFail::Open, OnFail::Open, Duration::from_secs(3), 0).unwrap();
    let (outcome, status) = fold_failure(DriverFailure::ForcedClosed, &open);
    assert_eq!(
        outcome,
        Err(GuardrailUnavailable {
            cause: DriverFailure::ForcedClosed
        })
    );
    assert_eq!(status, GuardrailStatus::FailedClosed);
}

#[test]
fn num_retries_above_five_is_rejected() {
    let build = |retries| {
        FailurePolicy::new(
            OnFail::Closed,
            OnFail::Closed,
            Duration::from_secs(1),
            retries,
        )
    };
    assert_eq!(build(6), Err(FailurePolicyError::TooManyRetries(6)));
    assert_eq!(build(255), Err(FailurePolicyError::TooManyRetries(255)));
    assert_eq!(build(5).unwrap().num_retries(), 5);
    assert_eq!(
        FailurePolicy::new(OnFail::Closed, OnFail::Closed, Duration::ZERO, 0),
        Err(FailurePolicyError::ZeroTimeout)
    );
    let default = FailurePolicy::default();
    assert_eq!(default.on_unreachable(), OnFail::Closed);
    assert_eq!(default.on_error(), OnFail::Closed);
    assert_eq!(default.timeout(), DEFAULT_TIMEOUT);
    assert_eq!(default.timeout(), Duration::from_secs(10));
    assert_eq!(default.num_retries(), 0);
}

#[test]
fn guardrail_status_names_match_the_design() {
    let names: Vec<&str> = [
        GuardrailStatus::Success,
        GuardrailStatus::Flagged,
        GuardrailStatus::Intervened,
        GuardrailStatus::FailedOpen,
        GuardrailStatus::FailedClosed,
        GuardrailStatus::NotRun,
    ]
    .iter()
    .map(GuardrailStatus::as_str)
    .collect();
    assert_eq!(
        names,
        [
            "success",
            "flagged",
            "intervened",
            "failed_open",
            "failed_closed",
            "not_run"
        ]
    );
}

#[test]
fn stream_policy_is_read_from_the_column_and_the_parameters() {
    use litellm_domain::guardrails::stream::StreamPolicyParseError;
    use serde_json::json;

    let none = json!({});
    assert_eq!(
        StreamPolicy::from_config(None, &none),
        Ok(StreamPolicy::Sampled { every: 5 })
    );
    assert_eq!(
        StreamPolicy::from_config(Some("sampled"), &json!({ "sampling_rate": 3 })),
        Ok(StreamPolicy::Sampled { every: 3 })
    );
    assert_eq!(
        StreamPolicy::from_config(Some("sampled"), &none),
        Ok(StreamPolicy::Sampled { every: 5 })
    );
    assert_eq!(
        StreamPolicy::from_config(Some("holdback"), &json!({ "stream_holdback_chars": 40 })),
        Ok(StreamPolicy::Holdback { chars: 40 })
    );
    assert_eq!(
        StreamPolicy::from_config(Some("reversible"), &json!({ "stream_holdback_chars": 8 })),
        Ok(StreamPolicy::Reversible { holdback_chars: 8 })
    );
    for (name, policy) in [
        ("buffer_until_moderated", StreamPolicy::BufferUntilModerated),
        ("end_of_stream_only", StreamPolicy::EndOfStreamOnly),
        ("incremental_diff", StreamPolicy::IncrementalDiff),
    ] {
        assert_eq!(StreamPolicy::from_config(Some(name), &none), Ok(policy));
    }
    assert_eq!(
        StreamPolicy::from_config(Some("holdback"), &none),
        Err(StreamPolicyParseError::Param("stream_holdback_chars")),
        "a holdback has no default length"
    );
    assert_eq!(
        StreamPolicy::from_config(Some("holdback"), &json!({ "stream_holdback_chars": 0 })),
        Err(StreamPolicyParseError::Invalid(
            StreamPolicyError::ZeroHoldback
        ))
    );
    assert_eq!(
        StreamPolicy::from_config(Some("sampled"), &json!({ "sampling_rate": 0 })),
        Err(StreamPolicyParseError::Invalid(
            StreamPolicyError::ZeroSampling
        ))
    );
    assert_eq!(
        StreamPolicy::from_config(Some("sampled"), &json!({ "sampling_rate": "often" })),
        Err(StreamPolicyParseError::Param("sampling_rate"))
    );
    assert_eq!(
        StreamPolicy::from_config(Some("sampled"), &json!({ "sampling_rate": 4294967296u64 })),
        Err(StreamPolicyParseError::Param("sampling_rate")),
        "a count that does not fit is refused, not truncated"
    );
    assert_eq!(
        StreamPolicy::from_config(Some("hold_back"), &none),
        Err(StreamPolicyParseError::Unknown)
    );
}

#[test]
fn stream_policy_zero_holdback_is_rejected() {
    assert_eq!(
        StreamPolicy::Holdback { chars: 0 }.validate(),
        Err(StreamPolicyError::ZeroHoldback)
    );
    assert_eq!(
        StreamPolicy::Reversible { holdback_chars: 0 }.validate(),
        Err(StreamPolicyError::ZeroHoldback)
    );
    assert_eq!(
        StreamPolicy::Sampled { every: 0 }.validate(),
        Err(StreamPolicyError::ZeroSampling)
    );
    for ok in [
        StreamPolicy::Holdback { chars: 1 },
        StreamPolicy::Reversible { holdback_chars: 64 },
        StreamPolicy::Sampled { every: 1 },
        StreamPolicy::BufferUntilModerated,
        StreamPolicy::EndOfStreamOnly,
        StreamPolicy::IncrementalDiff,
    ] {
        assert_eq!(ok.validate(), Ok(ok));
    }
    assert_eq!(StreamPolicy::default(), StreamPolicy::Sampled { every: 5 });
}

#[test]
fn stream_scope_selects_the_call_kind() {
    assert!(StreamScope::Both.applies(true) && StreamScope::Both.applies(false));
    assert!(StreamScope::Streaming.applies(true) && !StreamScope::Streaming.applies(false));
    assert!(!StreamScope::NonStreaming.applies(true) && StreamScope::NonStreaming.applies(false));
}

#[test]
fn enforced_cannot_be_opted_out() {
    let cands = candidates(vec![
        cand(1, MountSource::Enforced),
        cand(2, MountSource::DefaultOn),
        cand(3, MountSource::DefaultOn),
        cand(4, MountSource::Team),
    ]);
    let opts = ResolveOptions {
        disable_global: true,
        opted_out: BTreeSet::from([gid(1), gid(2), gid(3), gid(4)]),
    };
    let set = resolve(&cands, &opts);
    assert_eq!(ids(&set), [gid(1), gid(4)]);

    let selective = ResolveOptions {
        disable_global: false,
        opted_out: BTreeSet::from([gid(2)]),
    };
    assert_eq!(ids(&resolve(&cands, &selective)), [gid(1), gid(3), gid(4)]);
}

#[test]
fn request_can_add_but_not_remove_default_on() {
    let cands = candidates(vec![
        cand(1, MountSource::DefaultOn),
        cand(2, MountSource::Request),
    ]);
    let set = resolve(&cands, &ResolveOptions::default());
    assert_eq!(ids(&set), [gid(1), gid(2)]);

    let with_request_add = candidates(vec![
        cand(1, MountSource::DefaultOn),
        cand(1, MountSource::Request),
    ]);
    let opted_out = ResolveOptions {
        disable_global: true,
        opted_out: BTreeSet::new(),
    };
    let set = resolve(&with_request_add, &opted_out);
    assert_eq!(set.members().len(), 1);
    assert_eq!(set.members()[0].sources, [MountSource::Request]);
}

#[test]
fn policy_source_survives_opt_out() {
    let cands = candidates(vec![
        cand(1, MountSource::DefaultOn),
        cand(1, MountSource::Policy),
    ]);
    let opts = ResolveOptions {
        disable_global: true,
        opted_out: BTreeSet::from([gid(1)]),
    };
    let set = resolve(&cands, &opts);
    assert_eq!(set.members().len(), 1);
    assert_eq!(set.members()[0].sources, [MountSource::Policy]);
}

#[test]
fn modification_without_permission_is_403_code() {
    let denied = TeamGuardrailFlags {
        allow_request_modification: false,
    };
    let allowed = TeamGuardrailFlags {
        allow_request_modification: true,
    };
    let fields = [
        (
            RequestGuardrailFields {
                guardrails: true,
                ..RequestGuardrailFields::default()
            },
            "guardrails",
        ),
        (
            RequestGuardrailFields {
                policies: true,
                ..RequestGuardrailFields::default()
            },
            "policies",
        ),
        (
            RequestGuardrailFields {
                disable_global_guardrails: true,
                ..RequestGuardrailFields::default()
            },
            "disable_global_guardrails",
        ),
        (
            RequestGuardrailFields {
                opted_out_global_guardrails: true,
                ..RequestGuardrailFields::default()
            },
            "opted_out_global_guardrails",
        ),
    ];
    for (req, name) in fields {
        let err = may_modify(&denied, &req).unwrap_err();
        assert_eq!(err.fields, [name]);
        assert!(may_modify(&allowed, &req).is_ok(), "{name}");
    }
    assert!(may_modify(&denied, &RequestGuardrailFields::default()).is_ok());
    let all = RequestGuardrailFields {
        guardrails: true,
        policies: true,
        disable_global_guardrails: true,
        opted_out_global_guardrails: true,
    };
    assert_eq!(may_modify(&denied, &all).unwrap_err().fields.len(), 4);
    assert_eq!(
        litellm_domain::guardrails::mounts::ModifyForbidden::STATUS,
        403
    );
    assert_eq!(
        litellm_domain::guardrails::mounts::ModifyForbidden::CODE,
        "guardrail_modification_forbidden"
    );
}

#[test]
fn ordering_matches_design() {
    let levels = [
        (1, MountSource::Key),
        (2, MountSource::Request),
        (3, MountSource::Org),
        (4, MountSource::ModelGroup),
        (5, MountSource::DefaultOn),
        (6, MountSource::Project),
        (7, MountSource::Team),
    ];
    let mut items: Vec<MountCandidate> = levels.iter().map(|(i, s)| cand(*i, *s)).collect();
    let early = MountCandidate {
        priority: -1,
        ..cand(8, MountSource::Request)
    };
    let policy = MountCandidate {
        priority: 50,
        ..cand(9, MountSource::Policy)
    };
    items.push(early);
    items.push(policy);
    let set = resolve(&candidates(items), &ResolveOptions::default());
    assert_eq!(
        ids(&set),
        [
            gid(9),
            gid(8),
            gid(5),
            gid(3),
            gid(7),
            gid(6),
            gid(1),
            gid(4),
            gid(2)
        ],
        "policy first, then priority, then global/org/team/project/key/model group/request"
    );

    let mixed = candidates(vec![
        MountCandidate {
            run_in_parallel: true,
            ..cand(1, MountSource::Team)
        },
        cand(2, MountSource::Team),
        MountCandidate {
            scan_raw_request: true,
            run_in_parallel: true,
            ..cand(3, MountSource::Org)
        },
        cand(4, MountSource::Key),
        MountCandidate {
            run_in_parallel: true,
            ..cand(5, MountSource::Key)
        },
    ]);
    let set = resolve(&mixed, &ResolveOptions::default());
    let exec = order(&set);
    let of = |members: &[&litellm_domain::guardrails::mounts::FrozenMember]| -> Vec<GuardrailId> {
        members.iter().map(|m| m.guardrail).collect()
    };
    assert_eq!(of(&exec.serial), [gid(2), gid(4)]);
    assert_eq!(of(&exec.parallel), [gid(1), gid(5)]);
    assert_eq!(of(&exec.raw_snapshot), [gid(3)]);

    let verdicts = [
        Verdict::Allow,
        Verdict::Route(group(7)),
        Verdict::Flag(Detection {
            categories: Vec::new(),
            score: None,
            entities: Vec::new(),
        }),
        Verdict::Route(group(8)),
    ];
    assert_eq!(first_route(&verdicts), Some(&group(7)));
    assert_eq!(first_route(&verdicts[..1]), None);
}

#[test]
fn resolution_is_deterministic_for_equal_inputs() {
    let items = vec![
        cand(3, MountSource::Key),
        cand(1, MountSource::DefaultOn),
        cand(2, MountSource::Team),
        cand(3, MountSource::Org),
        cand(1, MountSource::Request),
        cand(4, MountSource::Team),
    ];
    let opts = ResolveOptions::default();
    let forward = resolve(&candidates(items.clone()), &opts);
    assert_eq!(forward, resolve(&candidates(items.clone()), &opts));
    let reversed: Vec<MountCandidate> = items.into_iter().rev().collect();
    assert_eq!(forward, resolve(&candidates(reversed), &opts));
    let merged = forward
        .members()
        .iter()
        .find(|m| m.guardrail == gid(3))
        .unwrap();
    assert_eq!(merged.sources, [MountSource::Org, MountSource::Key]);
}

fn scope(max: usize, on_oversize: OnOversize) -> ScanScope {
    ScanScope {
        max_input_chars: Some(max),
        on_oversize,
        ..ScanScope::default()
    }
}

#[test]
fn padding_beyond_max_input_chars_is_not_waved_through() {
    let padded = input_with(&[("m/0", &format!("ok{}", "a".repeat(98))), ("m/1", "tail")]);
    assert_eq!(padded.text_chars(), 104);

    let closed = apply_oversize(padded.clone(), &scope(100, OnOversize::FailClosed));
    assert_eq!(closed, OversizeOutcome::Refuse);
    assert_eq!(closed.status_floor(), Some(GuardrailStatus::FailedClosed));

    let prefix = apply_oversize(padded.clone(), &scope(100, OnOversize::EvaluatePrefix));
    let OversizeOutcome::Prefix {
        input,
        unscanned_chars,
    } = &prefix
    else {
        panic!("expected a prefix, got {prefix:?}");
    };
    assert_eq!(*unscanned_chars, 4);
    assert_eq!(input.text_chars(), 100);
    assert_eq!(input.texts.len(), 1);
    assert_eq!(prefix.status_floor(), Some(GuardrailStatus::Flagged));

    let structured = GuardrailInput {
        structured_messages: Some(vec![
            Message {
                role: Role::User,
                text: format!("ok{}", "a".repeat(98)),
            },
            Message {
                role: Role::Assistant,
                text: "tail".to_owned(),
            },
        ]),
        ..padded.clone()
    };
    let OversizeOutcome::Prefix { input: cut, .. } =
        apply_oversize(structured, &scope(100, OnOversize::EvaluatePrefix))
    else {
        panic!("expected a prefix");
    };
    let kept = cut.structured_messages.unwrap();
    assert_eq!(
        kept.iter().map(|m| m.text.chars().count()).sum::<usize>(),
        100
    );
    assert_eq!(
        kept.len(),
        1,
        "the structured messages are cut with the texts"
    );
    let edge = GuardrailInput {
        structured_messages: Some(vec![Message {
            role: Role::User,
            text: "b".repeat(101),
        }]),
        ..padded.clone()
    };
    let OversizeOutcome::Prefix { input: cut, .. } =
        apply_oversize(edge, &scope(100, OnOversize::EvaluatePrefix))
    else {
        panic!("expected a prefix");
    };
    assert_eq!(
        cut.structured_messages.unwrap()[0].text.chars().count(),
        100
    );

    let skipped = apply_oversize(padded.clone(), &scope(100, OnOversize::Skip));
    assert_eq!(skipped, OversizeOutcome::Skipped { unscanned_chars: 4 });
    assert_eq!(skipped.status_floor(), Some(GuardrailStatus::NotRun));

    let exact = apply_oversize(padded.clone(), &scope(104, OnOversize::FailClosed));
    assert_eq!(exact, OversizeOutcome::Within(padded.clone()));
    assert_eq!(exact.status_floor(), None);
    let unbounded = apply_oversize(padded.clone(), &ScanScope::default());
    assert_eq!(unbounded, OversizeOutcome::Within(padded));
}

#[test]
fn oversize_prefix_cuts_on_character_boundaries_and_drops_later_texts() {
    let input = input_with(&[
        ("m/0", "\u{4E2D}\u{6587}\u{4E2D}\u{6587}"),
        ("m/1", "later"),
        ("m/2", "latest"),
    ]);
    let outcome = apply_oversize(input, &scope(3, OnOversize::EvaluatePrefix));
    let OversizeOutcome::Prefix {
        input,
        unscanned_chars,
    } = outcome
    else {
        panic!("expected a prefix");
    };
    assert_eq!(unscanned_chars, 12);
    assert_eq!(input.texts.len(), 1);
    assert_eq!(input.texts[0].text, "\u{4E2D}\u{6587}\u{4E2D}");
}

#[test]
fn scan_scope_defaults_are_safe() {
    let scope = ScanScope::default();
    assert_eq!(scope.on_oversize, OnOversize::FailClosed);
    assert_eq!(scope.stream_scope, StreamScope::Both);
    assert_eq!(scope.max_input_chars, None);
    assert!(!scope.skip_unscannable_attachments);
}

#[test]
fn scan_params_read_every_shared_key_and_reject_malformed_ones() {
    let scope = ScanScope::from_params(&serde_json::json!({
        "latest_role_message_only": true,
        "only_scan_new_messages": true,
        "skip_system_message": true,
        "skip_tool_message": true,
        "scan_only_tool_results": true,
        "inspect_embeddings": true,
        "max_input_chars": 4096,
        "on_oversize": "evaluate_prefix",
        "skip_unscannable_attachments": true,
        "stream_scope": "non_streaming",
        "logging_only_scope": "output",
        "unrelated_driver_key": 7
    }))
    .unwrap();
    assert!(scope.latest_role_message_only && scope.only_scan_new_messages);
    assert!(scope.skip_system_message && scope.skip_tool_message);
    assert!(scope.scan_only_tool_results && scope.inspect_embeddings);
    assert_eq!(scope.max_input_chars, Some(4096));
    assert_eq!(scope.on_oversize, OnOversize::EvaluatePrefix);
    assert!(scope.skip_unscannable_attachments);
    assert_eq!(scope.stream_scope, StreamScope::NonStreaming);
    assert_eq!(
        scope.logging_only_scope,
        Some(litellm_domain::guardrails::input::LoggingScope::Output)
    );
    assert_eq!(
        ScanScope::from_params(&serde_json::json!({})).unwrap(),
        ScanScope::default()
    );
    for (key, value) in [
        ("latest_role_message_only", serde_json::json!("yes")),
        ("max_input_chars", serde_json::json!(-1)),
        ("on_oversize", serde_json::json!("truncate")),
        ("stream_scope", serde_json::json!("sometimes")),
        ("logging_only_scope", serde_json::json!(3)),
    ] {
        let error = ScanScope::from_params(&serde_json::json!({ key: value })).unwrap_err();
        assert_eq!(error.0, key);
    }
}

#[test]
fn request_guardrail_fields_are_taken_out_of_the_body_and_flag_the_modification_permission() {
    use litellm_domain::guardrails::mounts::{MalformedGuardrails, RequestGuardrails};
    let take = |body: serde_json::Value| {
        let mut object = body.as_object().unwrap().clone();
        let taken = RequestGuardrails::take_from(&mut object);
        (taken, object)
    };

    let (taken, rest) = take(serde_json::json!({
        "model": "m",
        "guardrail_config": { "g": { "threshold": 0 } },
    }));
    assert_eq!(rest.keys().collect::<Vec<_>>(), ["model"]);
    assert_eq!(taken.unwrap(), RequestGuardrails::default());

    let (taken, rest) = take(serde_json::json!({
        "model": "m",
        "guardrails": ["plain", { "named": { "extra_body": { "k": 1 } } }, { "bare": null }],
        "policies": ["p"],
        "disable_global_guardrails": true,
        "opted_out_global_guardrails": ["g"]
    }));
    let taken = taken.unwrap();
    assert_eq!(rest.keys().collect::<Vec<_>>(), ["model"]);
    assert_eq!(taken.policies, ["p"]);
    assert_eq!(
        taken
            .requested
            .iter()
            .map(|r| (
                r.name.as_str(),
                r.extra_body.as_ref().map(|b| b["k"].clone())
            ))
            .collect::<Vec<_>>(),
        [
            ("plain", None),
            ("named", Some(serde_json::json!(1))),
            ("bare", None)
        ]
    );
    assert_eq!(
        taken.fields,
        RequestGuardrailFields {
            guardrails: true,
            policies: true,
            disable_global_guardrails: true,
            opted_out_global_guardrails: true,
        }
    );

    let (taken, rest) = take(serde_json::json!({
        "model": "m",
        "guardrails": null,
        "policies": [],
        "disable_global_guardrails": false,
        "opted_out_global_guardrails": []
    }));
    assert_eq!(taken.unwrap(), RequestGuardrails::default());
    assert_eq!(rest.keys().collect::<Vec<_>>(), ["model"]);

    for body in [
        serde_json::json!({ "guardrails": [1] }),
        serde_json::json!({ "guardrails": [{ "x": 5 }] }),
        serde_json::json!({ "guardrails": [{ "x": { "extra_body": [] } }] }),
        serde_json::json!({ "guardrails": [""] }),
        serde_json::json!({ "policies": [1] }),
        serde_json::json!({ "policies": ["has space"] }),
        serde_json::json!({ "policies": vec!["p"; 33] }),
    ] {
        assert_eq!(take(body.clone()).0, Err(MalformedGuardrails), "{body}");
    }
}

#[test]
fn price_override_is_an_object_of_non_negative_numbers() {
    use litellm_domain::guardrails::{PriceOverrideError, driver_params, price_override};
    use litellm_domain::usage::GuardrailUnitName;
    use serde_json::json;

    assert!(price_override(&json!({})).unwrap().is_empty());
    let prices = price_override(&json!({
        "price_override": { "contentPolicyUnits": 0.00015, "wordPolicyUnits": 0, "tiny": 1e-6 }
    }))
    .unwrap();
    assert_eq!(
        prices[&GuardrailUnitName::new("contentPolicyUnits")]
            .per_unit()
            .to_string(),
        "0.00015"
    );
    assert!(
        prices[&GuardrailUnitName::new("wordPolicyUnits")]
            .per_unit()
            .is_zero()
    );
    assert_eq!(prices.len(), 3);
    for (bad, error) in [
        (
            json!({"price_override": {"u": -0.1}}),
            PriceOverrideError::Negative,
        ),
        (
            json!({"price_override": {"u": "1"}}),
            PriceOverrideError::NotANumber,
        ),
        (
            json!({"price_override": [1]}),
            PriceOverrideError::NotAnObject,
        ),
    ] {
        assert_eq!(price_override(&bad), Err(error), "{bad}");
    }
    assert_eq!(
        driver_params(&json!({"price_override": {"u": 1}, "keep": true})),
        json!({"keep": true}),
        "a driver never sees the price"
    );
}
