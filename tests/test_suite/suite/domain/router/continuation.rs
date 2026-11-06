use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::continuation::{
    ContinuationContext, DeltaFacts, Emitted, LastTurn, MAX_CONTINUATIONS, PrefillPlan,
    continued_text, disqualifying, eligible, prefill_plan, reduced_cap, resendable_whitespace,
};
use litellm_domain::router::policy::RoutingPolicy;

fn emitted() -> Emitted {
    Emitted {
        text: "Hello world".to_owned(),
        output_tokens: 3,
        disqualified: false,
    }
}

fn context() -> ContinuationContext {
    ContinuationContext {
        enabled: true,
        continuations: 0,
        error_class: UpstreamErrorClass::Overloaded,
        constrained: false,
        blocking_post_call: false,
        remaining_output_cap: Some(97),
    }
}

fn reason(e: &Emitted, cx: &ContinuationContext) -> &'static str {
    eligible(e, cx).unwrap_err().reason
}

#[test]
fn disabled_by_default() {
    assert!(!RoutingPolicy::default().mid_stream_continuation);
    let off = ContinuationContext {
        enabled: false,
        ..context()
    };
    assert_eq!(reason(&emitted(), &off), "disabled");
}

#[test]
fn a_stream_is_continued_a_bounded_number_of_times() {
    assert_eq!(MAX_CONTINUATIONS, 2);
    let last_allowed = ContinuationContext {
        continuations: MAX_CONTINUATIONS - 1,
        ..context()
    };
    assert!(eligible(&emitted(), &last_allowed).is_ok());
    let spent = ContinuationContext {
        continuations: MAX_CONTINUATIONS,
        ..context()
    };
    assert_eq!(reason(&emitted(), &spent), "continuation_limit");
}

#[test]
fn a_cut_answer_of_plain_text_is_continued() {
    assert!(eligible(&emitted(), &context()).is_ok());
}

#[test]
fn nothing_written_is_not_continued() {
    let blank = Emitted {
        text: String::new(),
        output_tokens: 0,
        disqualified: false,
    };
    assert_eq!(reason(&blank, &context()), "nothing_emitted");
}

#[test]
fn not_continued_after_tool_call_or_reasoning() {
    let rows = [
        DeltaFacts {
            tool_call: true,
            ..DeltaFacts::default()
        },
        DeltaFacts {
            reasoning: true,
            ..DeltaFacts::default()
        },
        DeltaFacts {
            audio: true,
            ..DeltaFacts::default()
        },
        DeltaFacts {
            image: true,
            ..DeltaFacts::default()
        },
        DeltaFacts {
            annotation: true,
            ..DeltaFacts::default()
        },
        DeltaFacts {
            refusal: true,
            ..DeltaFacts::default()
        },
        DeltaFacts {
            other_block: true,
            ..DeltaFacts::default()
        },
        DeltaFacts {
            finished: true,
            ..DeltaFacts::default()
        },
    ];
    for facts in rows {
        assert!(disqualifying(&facts), "{facts:?}");
        let tainted = Emitted {
            disqualified: disqualifying(&facts),
            ..emitted()
        };
        assert_eq!(
            reason(&tainted, &context()),
            "disqualifying_content",
            "{facts:?}"
        );
    }
    assert!(!disqualifying(&DeltaFacts::default()));
}

#[test]
fn not_continued_on_content_policy() {
    for class in [
        UpstreamErrorClass::ContentPolicy,
        UpstreamErrorClass::Auth,
        UpstreamErrorClass::BadRequest,
        UpstreamErrorClass::ContextWindow,
        UpstreamErrorClass::NotFound,
        UpstreamErrorClass::PaymentRequired,
    ] {
        let cx = ContinuationContext {
            error_class: class,
            ..context()
        };
        assert_eq!(reason(&emitted(), &cx), "error_class", "{class:?}");
    }
    for class in [
        UpstreamErrorClass::RateLimited,
        UpstreamErrorClass::Overloaded,
        UpstreamErrorClass::Server,
        UpstreamErrorClass::Timeout,
        UpstreamErrorClass::Connection,
    ] {
        let cx = ContinuationContext {
            error_class: class,
            ..context()
        };
        assert!(eligible(&emitted(), &cx).is_ok(), "{class:?}");
    }
}

#[test]
fn not_continued_when_constrained() {
    let cx = ContinuationContext {
        constrained: true,
        ..context()
    };
    assert_eq!(reason(&emitted(), &cx), "constrained_output");
}

#[test]
fn not_continued_with_a_blocking_post_call_plugin() {
    let cx = ContinuationContext {
        blocking_post_call: true,
        ..context()
    };
    assert_eq!(reason(&emitted(), &cx), "blocking_post_call");
}

#[test]
fn not_continued_when_no_output_left() {
    assert_eq!(reduced_cap(100, 100), None);
    assert_eq!(reduced_cap(100, 101), None);
    assert_eq!(reduced_cap(100, 99), Some(1));
    assert_eq!(reduced_cap(100, 0), Some(100));
    let cx = ContinuationContext {
        remaining_output_cap: reduced_cap(100, 100),
        ..context()
    };
    assert_eq!(reason(&emitted(), &cx), "no_output_left");
}

fn turn(assistant: bool, prefix: bool, text: Option<&str>) -> LastTurn {
    LastTurn {
        assistant,
        prefix,
        text: text.map(str::to_owned),
    }
}

#[test]
fn prefill_appends_assistant_prefix_turn() {
    assert_eq!(prefill_plan(None, "Hel"), Some(PrefillPlan::Append));
    assert_eq!(
        prefill_plan(Some(&turn(false, false, Some("hi"))), "Hel"),
        Some(PrefillPlan::Append)
    );
}

#[test]
fn prefill_extends_trailing_prefix_turn() {
    assert_eq!(
        prefill_plan(Some(&turn(true, true, Some("Once "))), "upon"),
        Some(PrefillPlan::ExtendTrailingPrefix("Once upon".to_owned()))
    );
    assert_eq!(
        prefill_plan(Some(&turn(true, true, None)), "upon"),
        None,
        "a prefix turn whose text cannot be read cannot be extended"
    );
}

#[test]
fn plain_trailing_assistant_turn_is_not_continued() {
    assert_eq!(
        prefill_plan(Some(&turn(true, false, Some("done"))), "Hel"),
        None
    );
}

#[test]
fn cut_mid_echo_is_not_continued() {
    assert_eq!(continued_text("Hello wor", "Hello"), None);
    assert_eq!(continued_text("Hello wor", ""), None);
}

#[test]
fn an_echoed_prefill_is_dropped_and_the_rest_kept() {
    assert_eq!(
        continued_text("Hello wor", "Hello world"),
        Some("ld".to_owned())
    );
    assert_eq!(
        continued_text("Hello wor", "Hello wor"),
        Some(String::new())
    );
}

#[test]
fn text_that_does_not_echo_is_kept_whole() {
    assert_eq!(
        continued_text("Hello wor", "ld and more"),
        Some("ld and more".to_owned())
    );
}

#[test]
fn resent_trailing_whitespace_is_dropped() {
    assert_eq!(resendable_whitespace("Hi "), " ");
    assert_eq!(resendable_whitespace("Hi \n "), " \n ");
    assert_eq!(resendable_whitespace("Hi"), "");
    assert_eq!(continued_text("Hi ", " there"), Some("there".to_owned()));
    assert_eq!(continued_text("Hi  ", " "), None);
    assert_eq!(continued_text("Hi  ", "  x"), Some("x".to_owned()));
}
