use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use litellm_callbacks::Abort;
use litellm_callbacks_parallel_request_limiter::{
    Backend, Candidate, Ceiling, Code, Ctx, Descriptor, Engine, FailureFacts, GuardedOp,
    LimiterState, LoggedCall, ModelFacts, Op, ParallelRequestLimiter, Policy, PolicyFacts,
    PostCallFailureFacts, PreCallFacts, PriorResponse, RateLimitedModel, Resolved, Settings,
    SocketClose, SuccessFacts, TargetFacts, TokenRateLimitType,
};
use litellm_redis_client::{
    Credentials, Namespace, RedisClient, RedisConfig, RedisUrl, Script, Target, Timeouts, commands,
};
use litellm_redis_store::{
    Number, Remote, Send as RedisSend,
    rate_limits::{
        AtomicCounter, AtomicReply, Counter, Entry, GuardedIncrement, Increment, Kind, Local,
        RateLimits, Scope,
    },
};
use litellm_redis_testing::{RedisServer, TcpProxy};
use litellm_secret_value::SecretValue;
use rstest::rstest;
use serde_json::json;

struct Clock(AtomicU64);

impl Clock {
    fn at(seconds: f64) -> Arc<Self> {
        Arc::new(Self(AtomicU64::new(seconds.to_bits())))
    }

    fn now(&self) -> f64 {
        f64::from_bits(self.0.load(Ordering::SeqCst))
    }
}

fn limiter(reservation: bool) -> (ParallelRequestLimiter, Arc<RateLimits>, Arc<Clock>) {
    limiter_over(reservation, |_| RateLimits::new(None, None))
}

fn limiter_whose_memory_shares_its_clock(
    reservation: bool,
) -> (ParallelRequestLimiter, Arc<RateLimits>, Arc<Clock>) {
    limiter_over(reservation, |clock| {
        RateLimits::with_clock(
            None,
            None,
            Arc::new(move || Duration::from_secs_f64(clock.now())),
        )
    })
}

fn limiter_over(
    reservation: bool,
    store: impl FnOnce(Arc<Clock>) -> RateLimits,
) -> (ParallelRequestLimiter, Arc<RateLimits>, Arc<Clock>) {
    let clock = Clock::at(1_700_000_000.5);
    let store = Arc::new(store(Arc::clone(&clock)));
    let now = Arc::clone(&clock);
    let engine = Engine::new(
        Arc::clone(&store),
        Settings {
            window_size: 60,
            tpm_reservation_enabled: reservation,
        },
        Arc::new(move || now.now()),
    );
    (ParallelRequestLimiter::new(engine), store, clock)
}

fn descriptors(value: serde_json::Value) -> Vec<Descriptor> {
    serde_json::from_value(value).unwrap()
}

fn facts(descriptors: Vec<Descriptor>, estimated: Option<i64>) -> PreCallFacts {
    PreCallFacts {
        call_id: Some("call".into()),
        descriptors,
        requested_model: Some("gpt".into()),
        estimated_tokens: estimated,
        reserved_model: None,
        ..PreCallFacts::default()
    }
}

fn count(store: &RateLimits, key: &str, value: &str, kind: Kind) -> Option<Local> {
    store
        .get_local(&Entry::Counter(Counter {
            scope: Scope {
                descriptor: key.into(),
                value: value.into(),
            },
            kind,
        }))
        .unwrap()
}

#[rstest]
#[tokio::test]
async fn the_rpm_limit_admits_up_to_the_limit_then_refuses_with_the_python_detail() {
    let (limiter, _, _) = limiter(true);
    let rpm = descriptors(
        json!([{"key": "api_key", "value": "k", "rate_limit": {"requests_per_unit": 2}}]),
    );
    for _ in 0..2 {
        let state = LimiterState::default();
        assert_eq!(
            limiter
                .pre_call(&state, facts(rpm.clone(), None), None)
                .await,
            None
        );
    }
    let refused: Abort = limiter
        .pre_call(&LimiterState::default(), facts(rpm, None), None)
        .await
        .unwrap();
    assert_eq!(refused.status, 429);
    assert_eq!(
        refused.message,
        "Rate limit exceeded for api_key: k. Limit type: requests. Current limit: 2, Remaining: 0. Limit resets at: 2023-11-14 22:14:20 UTC"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn taking_the_slot_waits_for_a_release_in_flight() {
    let (limiter, store, _) = limiter(true);
    let limiter = Arc::new(limiter);
    let parallel = descriptors(
        json!([{"key": "api_key", "value": "k", "rate_limit": {"max_parallel_requests": 2}}]),
    );
    let state = Arc::new(LimiterState::default());
    assert_eq!(
        limiter.pre_call(&state, facts(parallel, None), None).await,
        None
    );
    let guard = store.memory_guard();
    let releasing = tokio::spawn({
        let (limiter, state) = (Arc::clone(&limiter), Arc::clone(&state));
        async move { limiter.release_on_disconnect(&state).await }
    });
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    let taking = tokio::spawn({
        let (limiter, state) = (Arc::clone(&limiter), Arc::clone(&state));
        async move { limiter.take_parallel_slot(&state).await }
    });
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    drop(guard);
    releasing.await.unwrap();
    assert_eq!(taking.await.unwrap(), None);
}

#[rstest]
#[tokio::test]
async fn a_parallel_slot_is_held_until_post_call_success_releases_it() {
    let (limiter, _, _) = limiter(true);
    let parallel = descriptors(
        json!([{"key": "api_key", "value": "k", "rate_limit": {"max_parallel_requests": 1}}]),
    );
    let first = LimiterState::default();
    assert_eq!(
        limiter
            .pre_call(&first, facts(parallel.clone(), None), None)
            .await,
        None
    );
    let refused = limiter
        .pre_call(
            &LimiterState::default(),
            facts(parallel.clone(), None),
            None,
        )
        .await
        .unwrap();
    assert_eq!(refused.headers["rate_limit_type"], "max_parallel_requests");
    limiter.post_call_success(&first, Default::default()).await;
    assert_eq!(
        limiter
            .pre_call(&LimiterState::default(), facts(parallel, None), None)
            .await,
        None
    );
}

#[rstest]
#[case::in_memory(false)]
#[case::on_redis(true)]
#[tokio::test]
async fn a_call_a_full_team_refuses_leaves_the_key_rpm_unused(#[case] on_redis: bool) {
    let server = if on_redis {
        Some(RedisServer::start().await.unwrap())
    } else {
        None
    };
    let (limiter, _, _) = limiter_over(false, |_| {
        RateLimits::new(
            server.as_ref().map(|server| Remote {
                client: client_of(server.url()),
                default_ttl: Duration::from_secs(60),
            }),
            None,
        )
    });
    let team = json!({"key": "team", "value": "t", "rate_limit": {"max_parallel_requests": 1}});
    let holder = LimiterState::default();
    assert_eq!(
        limiter
            .pre_call(
                &holder,
                facts(descriptors(json!([team.clone()])), None),
                None
            )
            .await,
        None
    );
    let key_with_rpm = descriptors(json!([
        {"key": "api_key", "value": "k", "rate_limit": {"requests_per_unit": 2}},
        team,
    ]));
    for _ in 0..3 {
        let refused = limiter
            .pre_call(
                &LimiterState::default(),
                facts(key_with_rpm.clone(), None),
                None,
            )
            .await
            .unwrap();
        assert_eq!(refused.headers["rate_limit_type"], "max_parallel_requests");
    }
    limiter.post_call_success(&holder, Default::default()).await;

    for _ in 0..2 {
        let admitted = LimiterState::default();
        assert_eq!(
            limiter
                .pre_call(&admitted, facts(key_with_rpm.clone(), None), None)
                .await,
            None
        );
        limiter
            .post_call_success(&admitted, Default::default())
            .await;
    }
    let refused = limiter
        .pre_call(&LimiterState::default(), facts(key_with_rpm, None), None)
        .await
        .unwrap();
    assert_eq!(refused.headers["rate_limit_type"], "requests");
}

#[rstest]
#[tokio::test]
async fn a_reservation_is_settled_to_actual_usage_and_refunded_on_failure() {
    let (limiter, store, _) = limiter(true);
    let tpm = descriptors(
        json!([{"key": "api_key", "value": "k", "rate_limit": {"tokens_per_unit": 1000}}]),
    );
    let state = LimiterState::default();
    assert_eq!(
        limiter
            .pre_call(&state, facts(tpm.clone(), Some(300)), None)
            .await,
        None
    );
    assert_eq!(
        count(&store, "api_key", "k", Kind::Tokens),
        Some(Local::Number(Number::Int(300)))
    );
    limiter
        .settle_success(
            &state,
            SuccessFacts {
                call_id: Some("call".into()),
                total_tokens: 120,
                targets: TargetFacts {
                    user_api_key_hash: Some("k".into()),
                    ..TargetFacts::default()
                },
                ..SuccessFacts::default()
            },
            None,
        )
        .await;
    assert_eq!(
        count(&store, "api_key", "k", Kind::Tokens),
        Some(Local::Number(Number::Int(120)))
    );

    let failed = LimiterState::default();
    assert_eq!(
        limiter.pre_call(&failed, facts(tpm, Some(500)), None).await,
        None
    );
    limiter
        .post_call_failure(&failed, PostCallFailureFacts::default())
        .await;
    assert_eq!(
        count(&store, "api_key", "k", Kind::Tokens),
        Some(Local::Number(Number::Int(120)))
    );
}

fn key_usage(tokens: i64) -> SuccessFacts {
    SuccessFacts {
        call_id: Some("call".into()),
        total_tokens: tokens,
        targets: TargetFacts {
            user_api_key_hash: Some("k".into()),
            ..TargetFacts::default()
        },
        ..SuccessFacts::default()
    }
}

#[rstest]
#[case::outage_then_refusal_reserved(true, false, 0)]
#[case::refusal_then_refusal_reserved(true, true, 777)]
#[case::outage_then_refusal_unreserved(false, false, 0)]
#[case::refusal_then_refusal_unreserved(false, true, 777)]
#[tokio::test]
async fn every_billed_refusal_of_a_fallback_chain_counts_toward_key_tpm(
    #[case] reservation: bool,
    #[case] first_hop_billed: bool,
    #[case] first_hop_charged: i64,
) {
    let (limiter, store, _) = limiter(reservation);
    let tpm = descriptors(
        json!([{"key": "api_key", "value": "k", "rate_limit": {"tokens_per_unit": 10_000}}]),
    );
    let state = LimiterState::default();
    assert_eq!(
        limiter.pre_call(&state, facts(tpm, Some(300)), None).await,
        None
    );
    let counted_at_admission = i64::from(!reservation);

    if first_hop_billed {
        limiter
            .settle_billed_failure(&state, key_usage(777), None)
            .await;
    } else {
        limiter
            .settle_failure(
                &state,
                FailureFacts {
                    call_id: Some("call".into()),
                    ..FailureFacts::default()
                },
                None,
            )
            .await;
    }
    limiter
        .settle_billed_failure(&state, key_usage(900), None)
        .await;
    limiter.settle_success(&state, key_usage(1000), None).await;

    assert_eq!(
        count(&store, "api_key", "k", Kind::Tokens),
        Some(Local::Number(Number::Int(
            counted_at_admission + first_hop_charged + 900 + 1000
        )))
    );
}

#[rstest]
#[tokio::test]
async fn a_refused_fallback_hop_counts_toward_its_own_model_limit_on_the_key() {
    let (limiter, store, _) = limiter(true);
    let tpm = descriptors(json!([
        {"key": "model_per_key", "value": "k:gpt", "rate_limit": {"tokens_per_unit": 10_000}},
    ]));
    let state = LimiterState::default();
    let reserved = PreCallFacts {
        reserved_model: Some(RateLimitedModel {
            requested: "gpt".into(),
            group: "gpt".into(),
        }),
        ..facts(tpm, Some(300))
    };
    assert_eq!(limiter.pre_call(&state, reserved, None).await, None);
    state.stash().fallback_models.insert("hop".into());
    limiter
        .settle_failure(
            &state,
            FailureFacts {
                call_id: Some("call".into()),
                ..FailureFacts::default()
            },
            None,
        )
        .await;
    limiter
        .settle_billed_failure(
            &state,
            SuccessFacts {
                served_model: Some(RateLimitedModel {
                    requested: "hop".into(),
                    group: "hop".into(),
                }),
                models: [(
                    "hop".to_owned(),
                    ModelFacts {
                        candidates: vec![Candidate {
                            group: "hop".into(),
                            key_owns: false,
                            counts_cached_tokens: false,
                        }],
                        ptu: None,
                    },
                )]
                .into(),
                ..key_usage(900)
            },
            None,
        )
        .await;

    assert_eq!(
        count(&store, "model_per_key", "k:hop", Kind::Tokens),
        Some(Local::Number(Number::Int(900)))
    );
    assert_eq!(
        count(&store, "model_per_key", "k:gpt", Kind::Tokens),
        Some(Local::Number(Number::Int(0)))
    );
}

fn billed_refusal(prompt_tokens: i64) -> LoggedCall {
    serde_json::from_value(json!({
        "call_id": "call",
        "provider_billed": true,
        "combined": {"kind": "usage", "usage": {"kind": "chat", "members": {
            "prompt_tokens": prompt_tokens, "completion_tokens": 0, "total_tokens": prompt_tokens,
        }}},
    }))
    .unwrap()
}

#[rstest]
#[case::reserved(true)]
#[case::unreserved(false)]
#[tokio::test]
async fn every_billed_refusal_of_a_fallback_chain_counts_toward_project_itpm_under_an_output_limit(
    #[case] reservation: bool,
) {
    let (limiter, store, _) = limiter(reservation);
    let admitted: PreCallFacts = serde_json::from_value(json!({
        "call_id": "call",
        "requested_model": "gpt",
        "descriptors": [{"key": "model_per_project_itpm", "value": "p:gpt",
                         "rate_limit": {"tokens_per_unit": 10_000}}],
        "io_estimate": {"input_tokens": 300, "output_tokens": 50},
    }))
    .unwrap();
    let state = LimiterState::default();
    assert_eq!(limiter.pre_call(&state, admitted, None).await, None);

    let resolved = Resolved::default();
    let refuse = |prompt_tokens| {
        limiter.log_failure(
            Some(&state),
            false,
            billed_refusal(prompt_tokens),
            &resolved,
            TokenRateLimitType::Output,
            None,
        )
    };

    refuse(777).await;
    assert_eq!(
        count(&store, "model_per_project_itpm", "p:gpt", Kind::Tokens),
        Some(Local::Number(Number::Float(777.0)))
    );

    refuse(900).await;
    assert_eq!(
        count(&store, "model_per_project_itpm", "p:gpt", Kind::Tokens),
        Some(Local::Number(Number::Float(777.0 + 900.0)))
    );
}

#[rstest]
#[case::fits(300, false)]
#[case::over_the_limit(500, true)]
#[tokio::test]
async fn nested_tool_calls_are_checked_against_tpm_and_leave_the_requests_reservation_to_settle_at_its_end(
    #[case] tool_call_tokens: i64,
    #[case] refused: bool,
) {
    let (limiter, store, _) = limiter(true);
    let tpm = descriptors(
        json!([{"key": "api_key", "value": "k", "rate_limit": {"tokens_per_unit": 1000}}]),
    );
    let state = LimiterState::default();
    assert_eq!(
        limiter
            .pre_call(&state, facts(tpm.clone(), Some(600)), None)
            .await,
        None
    );
    for _ in 0..2 {
        let tool_call = PreCallFacts {
            call_id: None,
            nested_tool_call: true,
            ..facts(tpm.clone(), Some(tool_call_tokens))
        };
        assert_eq!(
            limiter.pre_call(&state, tool_call, None).await.is_some(),
            refused
        );
    }
    assert_eq!(
        count(&store, "api_key", "k", Kind::Tokens),
        Some(Local::Number(Number::Int(600)))
    );
    limiter
        .settle_success(
            &state,
            SuccessFacts {
                call_id: Some("call".into()),
                total_tokens: 15,
                targets: TargetFacts {
                    user_api_key_hash: Some("k".into()),
                    ..TargetFacts::default()
                },
                ..SuccessFacts::default()
            },
            None,
        )
        .await;
    assert_eq!(
        count(&store, "api_key", "k", Kind::Tokens),
        Some(Local::Number(Number::Int(15)))
    );
}

#[rstest]
#[case::no_window_open(None, 1092)]
#[case::window_open(Some(600), 500)]
#[tokio::test]
async fn an_unreserved_charge_counts_toward_the_next_reservation(
    #[case] admitted_first: Option<i64>,
    #[case] charged: i64,
) {
    let (limiter, _, _) = limiter(true);
    let tpm = descriptors(
        json!([{"key": "api_key", "value": "k", "rate_limit": {"tokens_per_unit": 1000}}]),
    );
    if let Some(reserved) = admitted_first {
        assert_eq!(
            limiter
                .pre_call(
                    &LimiterState::default(),
                    facts(tpm.clone(), Some(reserved)),
                    None
                )
                .await,
            None
        );
    }
    limiter
        .settle_turn(
            &LimiterState::default(),
            SuccessFacts {
                total_tokens: charged,
                targets: TargetFacts {
                    user_api_key_hash: Some("k".into()),
                    ..TargetFacts::default()
                },
                ..SuccessFacts::default()
            },
            None,
        )
        .await;

    let refused = limiter
        .pre_call(&LimiterState::default(), facts(tpm, Some(10)), None)
        .await
        .expect("admitted past tpm_limit");
    assert_eq!(refused.status, 429);
    assert_eq!(refused.headers["rate_limit_type"], "tokens");
}

#[rstest]
#[tokio::test]
async fn a_refund_into_no_window_cannot_offset_a_later_charge() {
    let (limiter, _, _) = limiter(true);
    limiter
        .engine()
        .refund_reserved(
            &[("api_key".into(), "k".into())],
            50,
            &[],
            Ctx {
                policy: Policy::default(),
                request: None,
            },
        )
        .await;
    limiter
        .settle_turn(
            &LimiterState::default(),
            SuccessFacts {
                total_tokens: 1092,
                targets: TargetFacts {
                    user_api_key_hash: Some("k".into()),
                    ..TargetFacts::default()
                },
                ..SuccessFacts::default()
            },
            None,
        )
        .await;

    let tpm = descriptors(
        json!([{"key": "api_key", "value": "k", "rate_limit": {"tokens_per_unit": 1080}}]),
    );
    assert!(
        limiter
            .pre_call(&LimiterState::default(), facts(tpm, Some(10)), None)
            .await
            .is_some()
    );
}

#[rstest]
#[tokio::test]
async fn a_failure_settled_after_its_window_expired_counts_toward_the_next_reservation() {
    let (limiter, _, clock) = limiter_whose_memory_shares_its_clock(true);
    let tpm = descriptors(
        json!([{"key": "api_key", "value": "k", "rate_limit": {"tokens_per_unit": 1000}}]),
    );
    let failed = LimiterState::default();
    assert_eq!(
        limiter
            .pre_call(&failed, facts(tpm.clone(), Some(10)), None)
            .await,
        None
    );
    clock
        .0
        .store((1_700_000_090.5_f64).to_bits(), Ordering::SeqCst);
    limiter
        .post_call_failure(
            &failed,
            PostCallFailureFacts {
                tpm_actual: 1092,
                ..PostCallFailureFacts::default()
            },
        )
        .await;

    let refused = limiter
        .pre_call(&LimiterState::default(), facts(tpm, Some(10)), None)
        .await
        .expect("admitted past tpm_limit");
    assert_eq!(refused.headers["rate_limit_type"], "tokens");
}

#[rstest]
#[tokio::test]
async fn a_charge_stays_counted_while_a_hundred_other_keys_are_charged_in_its_window() {
    let (limiter, _, clock) = limiter_whose_memory_shares_its_clock(true);
    let charge = |key: String| SuccessFacts {
        total_tokens: 1092,
        targets: TargetFacts {
            user_api_key_hash: Some(key),
            ..TargetFacts::default()
        },
        ..SuccessFacts::default()
    };
    limiter
        .settle_turn(&LimiterState::default(), charge("k".into()), None)
        .await;
    clock
        .0
        .store((1_700_000_001.5_f64).to_bits(), Ordering::SeqCst);
    for other in 0..100 {
        limiter
            .settle_turn(
                &LimiterState::default(),
                charge(format!("other-{other}")),
                None,
            )
            .await;
    }

    let tpm = descriptors(
        json!([{"key": "api_key", "value": "k", "rate_limit": {"tokens_per_unit": 1000}}]),
    );
    let refused = limiter
        .pre_call(&LimiterState::default(), facts(tpm, Some(10)), None)
        .await
        .expect("admitted past tpm_limit");
    assert_eq!(refused.headers["rate_limit_type"], "tokens");
}

#[rstest]
#[tokio::test]
async fn a_window_opened_over_a_leftover_counter_holds_the_charge_for_the_whole_window() {
    let (limiter, store, clock) = limiter_whose_memory_shares_its_clock(true);
    store
        .set_local(
            &Entry::Counter(Counter {
                scope: Scope {
                    descriptor: "api_key".into(),
                    value: "k".into(),
                },
                kind: Kind::Tokens,
            }),
            Local::Number(Number::Int(5)),
            Some(Duration::from_secs(60)),
        )
        .unwrap();
    clock
        .0
        .store((1_700_000_030.5_f64).to_bits(), Ordering::SeqCst);
    limiter
        .settle_turn(
            &LimiterState::default(),
            SuccessFacts {
                total_tokens: 1092,
                targets: TargetFacts {
                    user_api_key_hash: Some("k".into()),
                    ..TargetFacts::default()
                },
                ..SuccessFacts::default()
            },
            None,
        )
        .await;
    clock
        .0
        .store((1_700_000_065.5_f64).to_bits(), Ordering::SeqCst);

    let tpm = descriptors(
        json!([{"key": "api_key", "value": "k", "rate_limit": {"tokens_per_unit": 1000}}]),
    );
    let refused = limiter
        .pre_call(&LimiterState::default(), facts(tpm, Some(10)), None)
        .await
        .expect("admitted past tpm_limit");
    assert_eq!(refused.headers["rate_limit_type"], "tokens");
}

#[rstest]
#[case::cached_tokens_left_out(false, 120)]
#[case::cached_tokens_counted(true, 920)]
#[tokio::test]
async fn a_team_model_limit_counts_cached_tokens_only_when_the_team_asks(
    #[case] counts_cached_tokens: bool,
    #[case] team_model_tokens: i64,
) {
    let (limiter, store, _) = limiter(true);
    let tpm = descriptors(json!([
        {"key": "team", "value": "t", "rate_limit": {"tokens_per_unit": 5000}},
        {"key": "model_per_team", "value": "t:gpt", "rate_limit": {"tokens_per_unit": 5000}},
    ]));
    let state = LimiterState::default();
    assert_eq!(
        limiter.pre_call(&state, facts(tpm, Some(300)), None).await,
        None
    );
    let model = RateLimitedModel {
        requested: "gpt".into(),
        group: "gpt".into(),
    };
    limiter
        .settle_success(
            &state,
            SuccessFacts {
                call_id: Some("call".into()),
                total_tokens: 120,
                cached_tokens_left_out: 800,
                team_label: "t".into(),
                targets: TargetFacts {
                    user_api_key_team_id: Some("t".into()),
                    ..TargetFacts::default()
                },
                served_model: Some(model),
                models: [(
                    "gpt".to_owned(),
                    ModelFacts {
                        candidates: vec![Candidate {
                            group: "gpt".into(),
                            key_owns: false,
                            counts_cached_tokens,
                        }],
                        ptu: None,
                    },
                )]
                .into(),
                ..SuccessFacts::default()
            },
            None,
        )
        .await;
    assert_eq!(
        count(&store, "team", "t", Kind::Tokens),
        Some(Local::Number(Number::Int(120)))
    );
    assert_eq!(
        count(&store, "model_per_team", "t:gpt", Kind::Tokens),
        Some(Local::Number(Number::Int(team_model_tokens)))
    );
}

#[rstest]
#[tokio::test]
async fn a_fallback_sharing_the_reserved_team_model_scope_settles_cached_tokens_once() {
    let (limiter, store, _) = limiter(true);
    let tpm = descriptors(json!([
        {"key": "model_per_team", "value": "t:gpt", "rate_limit": {"tokens_per_unit": 5000}},
    ]));
    let state = LimiterState::default();
    let reserved = PreCallFacts {
        reserved_model: Some(RateLimitedModel {
            requested: "alias".into(),
            group: "gpt".into(),
        }),
        ..facts(tpm, Some(1000))
    };
    assert_eq!(limiter.pre_call(&state, reserved, None).await, None);
    state.stash().fallback_models.insert("target".into());
    limiter
        .settle_success(
            &state,
            SuccessFacts {
                call_id: Some("call".into()),
                total_tokens: 120,
                cached_tokens_left_out: 800,
                team_label: "t".into(),
                targets: TargetFacts {
                    user_api_key_team_id: Some("t".into()),
                    ..TargetFacts::default()
                },
                served_model: Some(RateLimitedModel {
                    requested: "target".into(),
                    group: "gpt".into(),
                }),
                models: [(
                    "target".to_owned(),
                    ModelFacts {
                        candidates: vec![Candidate {
                            group: "gpt".into(),
                            key_owns: false,
                            counts_cached_tokens: true,
                        }],
                        ptu: None,
                    },
                )]
                .into(),
                ..SuccessFacts::default()
            },
            None,
        )
        .await;
    assert_eq!(
        count(&store, "model_per_team", "t:gpt", Kind::Tokens),
        Some(Local::Number(Number::Int(920)))
    );
}

#[rstest]
#[tokio::test]
async fn a_tpm_refusal_releases_the_slot_and_names_tokens() {
    let (limiter, _, _) = limiter(true);
    let both = descriptors(
        json!([{"key": "api_key", "value": "k", "rate_limit": {"tokens_per_unit": 100, "max_parallel_requests": 1}}]),
    );
    let state = LimiterState::default();
    let refused = limiter
        .pre_call(&state, facts(both.clone(), Some(500)), None)
        .await
        .unwrap();
    assert_eq!(refused.headers["rate_limit_type"], "tokens");
    assert!(state.snapshot().parallel_slot.is_none());
    assert!(state.snapshot().first_pass_admitted);
    assert_eq!(
        limiter
            .pre_call(&LimiterState::default(), facts(both, Some(50)), None)
            .await,
        None
    );
}

#[rstest]
#[tokio::test]
async fn the_memory_precheck_refuses_after_the_window_until_the_memory_entry_expires() {
    let (limiter, _, clock) = limiter(true);
    let rpm =
        descriptors(json!([{"key": "user", "value": "u", "rate_limit": {"requests_per_unit": 1}}]));
    assert_eq!(
        limiter
            .pre_call(&LimiterState::default(), facts(rpm.clone(), None), None)
            .await,
        None
    );
    assert!(
        limiter
            .pre_call(&LimiterState::default(), facts(rpm.clone(), None), None)
            .await
            .is_some()
    );
    clock
        .0
        .store((1_700_000_061.0_f64).to_bits(), Ordering::SeqCst);
    assert!(
        limiter
            .pre_call(&LimiterState::default(), facts(rpm, None), None)
            .await
            .is_some()
    );
}

#[rstest]
#[tokio::test]
async fn the_statuses_reach_the_logging_payload_headers() {
    let (limiter, _, _) = limiter(true);
    let rpm = descriptors(
        json!([{"key": "api_key", "value": "k", "rate_limit": {"requests_per_unit": 5}}]),
    );
    let state = Arc::new(LimiterState::default());
    assert_eq!(limiter.pre_call(&state, facts(rpm, None), None).await, None);
    let response = state.snapshot().rate_limit_response.unwrap();
    assert_eq!(response.overall, Code::Ok);
    let headers = litellm_callbacks_parallel_request_limiter::header_map(&response.statuses);
    assert_eq!(headers["x-ratelimit-api_key-remaining-requests"], json!(4));
}

#[rstest]
#[case::no_descriptors_keep_it(json!([]), false, vec!["dynamic"])]
#[case::a_reused_slot_keeps_it(json!([{"key": "api_key", "value": "k", "rate_limit": {"requests_per_unit": 5}}]), true, vec!["dynamic"])]
#[case::a_reused_slot_extends_it_with_tokens(json!([{"key": "api_key", "value": "k", "rate_limit": {"tokens_per_unit": 500}}]), true, vec!["dynamic", "api_key"])]
#[case::a_fresh_first_pass_replaces_it(json!([{"key": "api_key", "value": "k", "rate_limit": {"requests_per_unit": 5}}]), false, vec!["api_key"])]
#[tokio::test]
async fn the_response_another_limiter_stored_is_kept_like_the_python_stash(
    #[case] limits: serde_json::Value,
    #[case] reuses_request_slot: bool,
    #[case] keys: Vec<&str>,
) {
    let (limiter, _, _) = limiter(true);
    let prior: PriorResponse = serde_json::from_value(json!({
        "overall_code": "OK",
        "statuses": [{"code": "OK", "current_limit": 9, "limit_remaining": 8,
                      "rate_limit_type": "requests", "descriptor_key": "dynamic"}],
    }))
    .unwrap();
    let state = Arc::new(LimiterState::default());
    let admitted = PreCallFacts {
        reuses_request_slot,
        prior_response: Some(prior),
        ..facts(descriptors(limits), Some(10))
    };
    assert_eq!(limiter.pre_call(&state, admitted, None).await, None);
    let statuses = state.snapshot().rate_limit_response.unwrap().statuses;
    assert_eq!(
        statuses
            .iter()
            .map(|status| status.descriptor_key.as_str())
            .collect::<Vec<_>>(),
        keys
    );
}

fn tokens(store: &RateLimits, key: &str, value: &str) -> Option<f64> {
    match count(store, key, value, Kind::Tokens)? {
        Local::Number(number) => Some(number.as_f64()),
        _ => None,
    }
}

fn key_tokens(store: &RateLimits) -> Option<f64> {
    tokens(store, "api_key", "k")
}

#[rstest]
#[case::no_slot(json!({"tokens_per_unit": 10000}))]
#[case::reused_slot(json!({"tokens_per_unit": 10000, "max_parallel_requests": 1}))]
#[tokio::test]
async fn a_tool_call_inside_the_request_keeps_the_requests_rate_limit_headers(
    #[case] limits: serde_json::Value,
) {
    let (limiter, _, _) = limiter(true);
    let limited = descriptors(json!([{"key": "api_key", "value": "k", "rate_limit": limits}]));
    let state = Arc::new(LimiterState::default());
    assert_eq!(
        limiter
            .pre_call(&state, facts(limited.clone(), Some(52)), None)
            .await,
        None
    );
    let tool_call = PreCallFacts {
        call_id: None,
        nested_tool_call: true,
        reuses_request_slot: state.snapshot().parallel_slot.is_some(),
        ..facts(limited, Some(1026))
    };
    assert_eq!(limiter.pre_call(&state, tool_call, None).await, None);
    let response = state.snapshot().rate_limit_response.unwrap();
    let headers = litellm_callbacks_parallel_request_limiter::header_map(&response.statuses);
    assert_eq!(headers["x-ratelimit-api_key-remaining-tokens"], json!(9948));
}

#[rstest]
#[case::turns_finished(SocketClose::TurnsFinished, 0.0)]
#[case::relay_failed(SocketClose::RelayFailed, 0.0)]
#[case::refused_at_open(SocketClose::RefusedAtOpen, 0.0)]
#[case::turn_unfinished(SocketClose::TurnUnfinished, 300.0)]
#[case::settled_by_its_log(SocketClose::SettledByItsLog, 300.0)]
#[tokio::test]
async fn a_socket_left_to_its_close_holds_its_tpm_and_ptu_through_its_failure_callbacks_until_the_close_settles_them(
    #[case] close: SocketClose,
    #[case] settled: f64,
) {
    let (limiter, store, _) = limiter(true);
    let socket = descriptors(json!([
        {"key": "api_key", "value": "k", "rate_limit": {"tokens_per_unit": 1000, "max_parallel_requests": 1}},
        {"key": "model_per_team_ptu", "value": "t:gpt", "rate_limit": {"tokens_per_unit": 2000}},
    ]));
    let state = LimiterState::default();
    let admitted = PreCallFacts {
        ptu_ceiling: Some(Ceiling {
            model_group: "gpt".into(),
            tpm_limit: 2000,
            output_to_input_ratio: 1.0,
            cached_input_ratio: 0.0,
        }),
        ..facts(socket, Some(300))
    };
    assert_eq!(limiter.pre_call(&state, admitted, None).await, None);
    limiter.leave_reservation_to_socket_close(&state);
    limiter
        .post_call_failure(&state, PostCallFailureFacts::default())
        .await;
    assert!(state.snapshot().parallel_slot.is_none());
    let ptu_tokens = || tokens(&store, "model_per_team_ptu", "t:gpt");
    assert_eq!(
        (key_tokens(&store), ptu_tokens()),
        (Some(300.0), Some(300.0))
    );
    limiter.close_socket(&state, close).await;
    limiter.close_socket(&state, close).await;
    assert_eq!(
        (key_tokens(&store), ptu_tokens()),
        (Some(settled), Some(settled))
    );
}

#[rstest]
#[tokio::test]
async fn a_socket_refund_after_its_window_rolled_over_leaves_the_next_window_alone() {
    let (limiter, store, clock) = limiter(true);
    let tpm = descriptors(
        json!([{"key": "api_key", "value": "k", "rate_limit": {"tokens_per_unit": 1000}}]),
    );
    let socket = LimiterState::default();
    assert_eq!(
        limiter
            .pre_call(&socket, facts(tpm.clone(), Some(300)), None)
            .await,
        None
    );
    clock
        .0
        .store((1_700_000_061.0_f64).to_bits(), Ordering::SeqCst);
    let next = LimiterState::default();
    assert_eq!(
        limiter.pre_call(&next, facts(tpm, Some(100)), None).await,
        None
    );
    let before = key_tokens(&store);
    limiter
        .close_socket(&socket, SocketClose::RelayFailed)
        .await;
    assert_eq!(key_tokens(&store), before);
}

fn client_of(url: &str) -> RedisClient {
    RedisClient::new(RedisConfig {
        target: Target::Url(RedisUrl {
            url: SecretValue::new(url.to_owned()),
            tls: None,
            db: None,
            username: None,
            password: None,
        }),
        credentials: Credentials::NONE,
        namespace: Namespace::default(),
        timeouts: Timeouts::new(Duration::from_millis(500), None),
        breaker: None,
        events: None,
        health_check: None,
        keepalive: true,
    })
    .unwrap()
}

fn tokens_of(descriptor: &str, value: &str, amount: i64) -> Increment {
    Increment {
        counter: Counter {
            scope: Scope {
                descriptor: descriptor.into(),
                value: value.into(),
            },
            kind: Kind::Tokens,
        },
        amount: Number::Int(amount),
        ttl: Some(Duration::from_secs(60)),
    }
}

#[derive(Clone, Copy, Debug)]
enum Release {
    PostCallSuccess,
    PostCallFailure,
    Disconnect,
    Settlement,
}

#[rstest]
#[case::post_call_success(Release::PostCallSuccess)]
#[case::post_call_failure(Release::PostCallFailure)]
#[case::disconnect(Release::Disconnect)]
#[case::settlement(Release::Settlement)]
#[tokio::test]
async fn a_release_under_forced_grouping_frees_the_team_slot_on_a_server_that_refuses_cross_slot_scripts(
    #[case] release: Release,
) {
    let server = RedisServer::start_owning_every_cluster_slot()
        .await
        .unwrap();
    let remote = Remote {
        client: client_of(server.url()),
        default_ttl: Duration::from_secs(60),
    };
    let (limiter, store, _) = limiter_over(false, |_| RateLimits::new(Some(remote), None));
    let key_and_team = descriptors(json!([
        {"key": "api_key", "value": "k", "rate_limit": {"max_parallel_requests": 5}},
        {"key": "team", "value": "t", "rate_limit": {"max_parallel_requests": 1}},
    ]));
    let gauges: Vec<Scope> = key_and_team.iter().map(Descriptor::scope).collect();
    assert_eq!(store.slot_groups(&gauges, true).len(), 2);
    let forced = |descriptors: Vec<Descriptor>| PreCallFacts {
        policy: PolicyFacts {
            force_grouping: true,
            ..PolicyFacts::default()
        },
        ..facts(descriptors, None)
    };
    let first = LimiterState::default();
    assert_eq!(
        limiter
            .pre_call(&first, forced(key_and_team.clone()), None)
            .await,
        None
    );

    match release {
        Release::PostCallSuccess => limiter.post_call_success(&first, Default::default()).await,
        Release::PostCallFailure => limiter.post_call_failure(&first, Default::default()).await,
        Release::Disconnect => limiter.release_on_disconnect(&first).await,
        Release::Settlement => {
            limiter
                .release_for_settlement(&first, Some("call"), None)
                .await
        }
    }

    assert_eq!(
        limiter
            .pre_call(&LimiterState::default(), forced(key_and_team), None)
            .await,
        None
    );
}

#[rstest]
#[tokio::test]
async fn a_slot_group_whose_script_fails_does_not_charge_the_groups_before_it_again() {
    let server = RedisServer::start().await.unwrap();
    let client = client_of(server.url());
    let sixty = Duration::from_secs(60);
    client
        .send(commands::set("{user:poisoned}:window", "1", sixty))
        .await
        .unwrap();
    client
        .send(commands::eval::<i64>(
            &Script::new("return redis.call('RPUSH', KEYS[1], 'not a number')"),
            &["{user:poisoned}:tokens"],
            Vec::<String>::new(),
        ))
        .await
        .unwrap();
    let remote = Remote {
        client: client.clone(),
        default_ttl: sixty,
    };
    let (limiter, store, _) = limiter_over(true, |_| RateLimits::new(Some(remote), None));
    let charges = [
        tokens_of("api_key", "charged", 100),
        tokens_of("user", "poisoned", 100),
    ];
    let scopes: Vec<Scope> = charges
        .iter()
        .map(|charge| charge.counter.scope.clone())
        .collect();
    assert_eq!(store.slot_groups(&scopes, true).len(), 2);

    limiter
        .engine()
        .increment_with_ttl_preservation(
            &charges,
            Ctx {
                policy: Policy {
                    force_grouping: true,
                    ..Policy::default()
                },
                request: None,
            },
        )
        .await;

    assert_eq!(
        client
            .send(commands::get::<String>("{api_key:charged}:tokens"))
            .await
            .unwrap(),
        Some("100".to_owned())
    );
}

#[rstest]
#[tokio::test]
async fn a_failing_team_slot_group_leaves_the_key_slot_held_in_redis_for_other_pods() {
    let server = RedisServer::start().await.unwrap();
    let client = client_of(server.url());
    client
        .send(commands::eval::<i64>(
            &Script::new("return redis.call('RPUSH', KEYS[1], 'not a sorted set')"),
            &["{team:t}:max_parallel_requests"],
            Vec::<String>::new(),
        ))
        .await
        .unwrap();
    let pod = || {
        let remote = Remote {
            client: client.clone(),
            default_ttl: Duration::from_secs(60),
        };
        limiter_over(false, |_| RateLimits::new(Some(remote), None))
    };
    let ((first, store, _), (second, _, _)) = (pod(), pod());
    let key_and_team = descriptors(json!([
        {"key": "api_key", "value": "k", "rate_limit": {"max_parallel_requests": 1}},
        {"key": "team", "value": "t", "rate_limit": {"max_parallel_requests": 5}},
    ]));
    let gauges: Vec<Scope> = key_and_team.iter().map(Descriptor::scope).collect();
    assert_eq!(store.slot_groups(&gauges, true).len(), 2);
    let forced = || PreCallFacts {
        policy: PolicyFacts {
            force_grouping: true,
            ..PolicyFacts::default()
        },
        ..facts(key_and_team.clone(), None)
    };

    assert_eq!(
        first
            .pre_call(&LimiterState::default(), forced(), None)
            .await,
        None
    );
    let refused: Abort = second
        .pre_call(&LimiterState::default(), forced(), None)
        .await
        .expect("the key's one slot is held in Redis by the first pod");

    assert_eq!(refused.status, 429);
    assert!(refused.message.contains("api_key"), "{}", refused.message);
}

#[rstest]
#[tokio::test]
async fn a_failing_team_slot_group_leaves_the_read_only_check_counting_the_key_slot_in_redis() {
    let server = RedisServer::start().await.unwrap();
    let client = client_of(server.url());
    client
        .send(commands::eval::<i64>(
            &Script::new("return redis.call('RPUSH', KEYS[1], 'not a sorted set')"),
            &["{team:t}:max_parallel_requests"],
            Vec::<String>::new(),
        ))
        .await
        .unwrap();
    let pod = || {
        let remote = Remote {
            client: client.clone(),
            default_ttl: Duration::from_secs(60),
        };
        limiter_over(false, |_| RateLimits::new(Some(remote), None))
    };
    let ((first, _, _), (second, _, _)) = (pod(), pod());
    let key_and_team = descriptors(json!([
        {"key": "api_key", "value": "k", "rate_limit": {"max_parallel_requests": 1}},
        {"key": "team", "value": "t", "rate_limit": {"max_parallel_requests": 5}},
    ]));
    let forced = || Ctx {
        policy: Policy {
            fail_closed: false,
            force_grouping: true,
        },
        request: None,
    };
    let taken = first
        .engine()
        .should_rate_limit(&key_and_team, false, true, Some("slot-1"), false, forced())
        .await
        .unwrap();
    assert_eq!(taken.overall, Code::Ok);

    let checked = second
        .engine()
        .should_rate_limit(&key_and_team, true, true, None, false, forced())
        .await
        .unwrap();

    assert_eq!(checked.overall, Code::OverLimit);
}

#[derive(Clone, Copy, Debug)]
enum Fault {
    UnansweredAfterRunning,
    ClosedAfterRunning,
    NeverArrived,
    RetryUnansweredToo,
}

struct FaultyRedis {
    _server: RedisServer,
    proxy: TcpProxy,
    raw: RedisClient,
    limiter: ParallelRequestLimiter,
    store: Arc<RateLimits>,
}

impl FaultyRedis {
    async fn start() -> Self {
        let server = RedisServer::start().await.unwrap();
        let proxy = TcpProxy::start(server.port()).await.unwrap();
        let remote = Remote {
            client: client_of(&format!("redis://127.0.0.1:{}", proxy.port())),
            default_ttl: Duration::from_secs(60),
        };
        let (limiter, store, _) = limiter_over(true, |_| RateLimits::new(Some(remote), None));
        Self {
            raw: client_of(server.url()),
            _server: server,
            proxy,
            limiter,
            store,
        }
    }

    // A cold script cache answers the first EVALSHA with NOSCRIPT, and a lost NOSCRIPT leaves the
    // script unrun, so both scripts run once before the fault, as in a proxy already serving
    async fn inject_once_the_scripts_are_cached(&self, fault: Fault) {
        let warm = tokens_of("api_key", "warm", 1);
        self.store
            .token_increment(RedisSend::Now, std::slice::from_ref(&warm))
            .unwrap()
            .await
            .unwrap();
        self.store
            .guarded_increment(
                RedisSend::Now,
                &GuardedIncrement {
                    counter: warm.counter,
                    expected_window_start: "0".to_owned(),
                    amount: warm.amount,
                    ttl: warm.ttl,
                },
            )
            .unwrap()
            .await
            .unwrap();
        match fault {
            Fault::UnansweredAfterRunning => self.proxy.drop_replies_on_open_connections(),
            Fault::ClosedAfterRunning => self.proxy.close_open_connections_after_their_next_reply(),
            Fault::NeverArrived => self.proxy.blackhole_open_connections(),
            Fault::RetryUnansweredToo => self.proxy.drop_every_reply(),
        }
    }

    async fn redis_tokens(&self, key: &str) -> Option<String> {
        self.raw.send(commands::get::<String>(key)).await.unwrap()
    }
}

fn without_a_request() -> Ctx<'static> {
    Ctx {
        policy: Policy::default(),
        request: None,
    }
}

#[rstest]
#[case::redis_ran_it_and_the_reply_was_lost(Fault::UnansweredAfterRunning, None)]
#[case::redis_ran_it_and_the_connection_closed(Fault::ClosedAfterRunning, None)]
#[case::the_send_never_reached_redis(Fault::NeverArrived, None)]
#[case::the_retry_got_no_reply_either(Fault::RetryUnansweredToo, Some(100.0))]
#[tokio::test]
async fn a_token_script_that_times_out_is_counted_once(
    #[case] fault: Fault,
    #[case] in_memory: Option<f64>,
) {
    let redis = FaultyRedis::start().await;
    redis.inject_once_the_scripts_are_cached(fault).await;

    redis
        .limiter
        .engine()
        .increment_with_ttl_preservation(&[tokens_of("api_key", "slow", 100)], without_a_request())
        .await;

    assert_eq!(
        redis.redis_tokens("{api_key:slow}:tokens").await,
        Some("100".to_owned())
    );
    assert_eq!(tokens(&redis.store, "api_key", "slow"), in_memory);
}

#[rstest]
#[case::redis_ran_it_and_the_reply_was_lost(Fault::UnansweredAfterRunning, None)]
#[case::redis_ran_it_and_the_connection_closed(Fault::ClosedAfterRunning, None)]
#[case::the_send_never_reached_redis(Fault::NeverArrived, None)]
#[case::the_retry_got_no_reply_either(Fault::RetryUnansweredToo, Some(50.0))]
#[tokio::test]
async fn a_guarded_adjustment_that_times_out_is_counted_once(
    #[case] fault: Fault,
    #[case] in_memory: Option<f64>,
) {
    let redis = FaultyRedis::start().await;
    let adjustment = tokens_of("team", "slow", 50);
    let AtomicReply::Applied(reserved) = redis
        .store
        .check_and_increment(
            RedisSend::Now,
            &[AtomicCounter {
                counter: adjustment.counter.clone(),
                limit: 1000,
                increment: 300,
                ttl_seconds: 60,
                window_size_seconds: 60,
            }],
        )
        .unwrap()
        .await
        .unwrap()
    else {
        panic!("the reservation was refused");
    };
    redis.inject_once_the_scripts_are_cached(fault).await;

    redis
        .limiter
        .engine()
        .apply_usage(
            &[Op::Guarded(GuardedOp {
                increment: adjustment,
                expected_window_start: reserved[0].window_start.to_string(),
                backend: Backend::Redis,
            })],
            without_a_request(),
        )
        .await;

    assert_eq!(
        redis.redis_tokens("{team:slow}:tokens").await,
        Some("350".to_owned())
    );
    assert_eq!(tokens(&redis.store, "team", "slow"), in_memory);
}
