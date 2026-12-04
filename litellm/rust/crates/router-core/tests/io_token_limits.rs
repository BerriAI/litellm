//! `enforce_model_rate_limits`' `itpm`/`otpm` half end to end against a scripted host: what an
//! attempt reserves from its deployment's token windows and how its outcome settles it.

use std::{
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use litellm_router_core::{
    Attempt, AttemptError, AttemptFailure, BilledResponse, Deployment, Error, FailureKind,
    InMemoryRouterCache, LimitCounter, LimitKind, Op, Router, RouterCache, RouterConfig,
    RouterDynamicConfig, RouterEvent, RouterHost, RouterRequest, RoutingContext, SelectStage,
    Served, TokenUsage, TokensUsed,
    health::Clock,
    host::{CacheReads, IoTokenFacts, Modalities},
    pre_call_checks::IoReservation,
};
use parking_lot::Mutex;
use rstest::rstest;
use serde_json::{Value, json};

/// 2026-01-01 10:00:00 UTC.
const TEN_O_CLOCK: u64 = 1_767_261_600;

/// A clock the host moves on while an attempt runs.
#[derive(Clone)]
struct SharedClock(Arc<AtomicU64>);

impl Clock for SharedClock {
    fn now(&self) -> SystemTime {
        UNIX_EPOCH + Duration::from_secs(self.0.load(Ordering::Relaxed))
    }
}

enum Outcome {
    Served(Option<TokensUsed>),
    Failed(AttemptError),
}

struct IoHost {
    facts: Option<IoTokenFacts>,
    /// A new Responses websocket's first turn, in input tokens on every candidate.
    turn_tokens: Option<u64>,
    outcomes: Mutex<VecDeque<Outcome>>,
    /// How long each attempt takes on the router's clock.
    takes: Duration,
    clock: Arc<AtomicU64>,
    cache: InMemoryRouterCache,
    carried: Mutex<Vec<Option<IoReservation>>>,
}

impl IoHost {
    fn new(facts: Option<IoTokenFacts>, outcomes: Vec<Outcome>) -> Self {
        Self {
            facts,
            turn_tokens: None,
            outcomes: Mutex::new(outcomes.into()),
            takes: Duration::ZERO,
            clock: Arc::new(AtomicU64::new(TEN_O_CLOCK)),
            cache: InMemoryRouterCache::default(),
            carried: Mutex::default(),
        }
    }

    async fn count(&self, kind: LimitKind, window: &str) -> Option<f64> {
        self.count_on("p1", kind, window).await
    }

    async fn count_on(&self, id: &str, kind: LimitKind, window: &str) -> Option<f64> {
        let counter = LimitCounter {
            deployment_id: id.to_owned(),
            model: format!("openai/{id}"),
            kind,
            window: window.to_owned(),
        };
        self.cache.limit_usage(&counter, f64::MAX).await.unwrap()
    }

    async fn fill(&self, id: &str, kind: LimitKind, tokens: i64) {
        let counter = LimitCounter {
            deployment_id: id.to_owned(),
            model: format!("openai/{id}"),
            kind,
            window: "10-00".to_owned(),
        };
        self.cache
            .add_limit_usage(&counter, tokens, Duration::from_secs(60))
            .await
            .unwrap();
    }
}

impl RouterHost for IoHost {
    type Response = ();
    type Failure = ();
    type Cache = InMemoryRouterCache;

    async fn attempt(&self, attempt: &Attempt) -> Result<Served<()>, AttemptFailure<()>> {
        self.carried.lock().push(attempt.io_reservation.clone());
        self.clock
            .fetch_add(self.takes.as_secs(), Ordering::Relaxed);
        match self.outcomes.lock().pop_front() {
            Some(Outcome::Failed(facts)) => Err(AttemptFailure::Failed { facts, raised: () }),
            Some(Outcome::Served(used)) => Ok(Served::new((), used)),
            None => Ok(Served::new((), Some(total(10)))),
        }
    }

    async fn io_token_facts(&self, _attempt: &Attempt) -> Result<Option<IoTokenFacts>, Error> {
        Ok(self.facts.clone())
    }

    async fn io_turn_tokens(
        &self,
        _ctx: &RoutingContext<'_>,
        candidates: &[Arc<Deployment>],
    ) -> Result<Option<Vec<u64>>, Error> {
        Ok(self
            .turn_tokens
            .map(|tokens| vec![tokens; candidates.len()]))
    }

    async fn select(
        &self,
        _stage: &SelectStage,
        _ctx: &RoutingContext<'_>,
        candidates: Vec<Arc<Deployment>>,
    ) -> Result<Vec<Arc<Deployment>>, Error> {
        Ok(candidates)
    }

    async fn allow_fallback(&self, _target: &str) -> Result<bool, AttemptError> {
        Ok(true)
    }

    async fn sleep(&self, _duration: Duration) {}

    fn observe(&self, _event: &RouterEvent) {}

    fn cache(&self) -> &InMemoryRouterCache {
        &self.cache
    }
}

fn facts(input_tokens: u64, requested_output: Option<u64>) -> IoTokenFacts {
    IoTokenFacts {
        input_tokens,
        requested_output,
        responses: false,
        catalog_max_output: None,
        output_share: 0.25,
        opens_socket: false,
    }
}

/// `primary`'s one deployment with `limits`, under `enforce_model_rate_limits`, on `host`'s clock.
fn router(limits: Value, host: &IoHost) -> Router {
    let params = json!({"model": "openai/p1"})
        .as_object()
        .into_iter()
        .chain(limits.as_object())
        .flatten()
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect::<serde_json::Map<_, _>>();
    router_of(
        json!([{"model_name": "primary", "litellm_params": params, "model_info": {"id": "p1"}}]),
        host,
    )
}

/// A router over `model_list`, under `enforce_model_rate_limits`, on `host`'s clock.
fn router_of(model_list: Value, host: &IoHost) -> Router {
    let config: RouterConfig = serde_json::from_value(json!({
        "model_list": model_list,
        "pre_call_checks": ["enforce_model_rate_limits"],
    }))
    .unwrap();
    let dynamic: RouterDynamicConfig = serde_json::from_value(json!({"num_retries": 0})).unwrap();
    Router::builder(config, dynamic)
        .clock(Arc::new(SharedClock(host.clock.clone())))
        .build()
        .unwrap()
}

async fn call(router: &Router, host: &IoHost) -> Result<(), String> {
    let request = RouterRequest {
        model: "primary".to_owned(),
        ..RouterRequest::default()
    };
    router
        .call(host, Op::from("acompletion"), request)
        .await
        .map(|_| ())
        .map_err(|ended| {
            ended
                .error
                .attempt()
                .and_then(|failure| failure.detail.as_deref().map(str::to_owned))
                .unwrap_or_default()
        })
}

#[tokio::test]
async fn an_attempt_past_its_input_window_is_refused_and_takes_nothing() {
    let host = IoHost::new(
        Some(facts(60, None)),
        vec![Outcome::Served(Some(answered(70, 0)))],
    );
    let router = router(json!({"itpm": 100}), &host);

    let first = call(&router, &host).await;
    let second = call(&router, &host).await;

    assert_eq!(
        (first, second, host.count(LimitKind::Itpm, "10-00").await),
        (
            Ok(()),
            Err("Model rate limit exceeded. ITPM limit=100, current usage=130".to_owned()),
            Some(70.0)
        )
    );
}

#[tokio::test]
async fn an_output_refusal_hands_back_the_input_already_reserved() {
    let host = IoHost::new(Some(facts(60, Some(50))), vec![]);
    let router = router(json!({"itpm": 100, "otpm": 10}), &host);

    let refused = call(&router, &host).await;

    assert_eq!(
        (refused, host.count(LimitKind::Itpm, "10-00").await),
        (
            Err("Model rate limit exceeded. OTPM limit=10, current usage=50".to_owned()),
            Some(0.0)
        )
    );
}

#[tokio::test]
async fn a_request_window_refusal_hands_back_the_io_tokens_reserved() {
    let host = IoHost::new(Some(facts(60, Some(50))), vec![]);
    let router = router(json!({"itpm": 100, "otpm": 100, "rpm": 0}), &host);

    let refused = call(&router, &host).await;

    assert_eq!(
        (
            refused,
            host.count(LimitKind::Itpm, "10-00").await,
            host.count(LimitKind::Otpm, "10-00").await,
        ),
        (
            Err("Model rate limit exceeded. RPM limit=0, current usage=1".to_owned()),
            Some(0.0),
            Some(0.0)
        )
    );
}

/// What each outcome leaves in the windows after reserving 40 input and 30 output tokens.
#[rstest]
#[case::a_success_settles_on_its_usage(Outcome::Served(Some(answered(25, 8))), (25.0, 8.0))]
#[case::a_success_settles_its_input_less_cache_reads_and_its_output_with_reasoning(Outcome::Served(Some(cache_read_and_reasoning())), (524.0, 12.0))]
#[case::a_success_without_usage_keeps_the_reservation(Outcome::Served(None), (40.0, 30.0))]
#[case::a_success_reporting_only_its_total_keeps_the_reservation(Outcome::Served(Some(total(33))), (40.0, 30.0))]
#[case::an_unbilled_failure_hands_its_tokens_back(Outcome::Failed(AttemptError::new(FailureKind::InternalServer, Some(500))), (0.0, 0.0))]
#[case::a_billed_failure_settles_on_its_answer(Outcome::Failed(billed(answered(5, 7))), (5.0, 7.0))]
#[case::a_billed_failure_reporting_only_its_total_keeps_the_reservation(Outcome::Failed(billed(total(33))), (40.0, 30.0))]
#[case::a_billed_failure_no_log_reports_keeps_the_reservation(Outcome::Failed(AttemptError { recorded: true, ..billed(answered(5, 7)) }), (40.0, 30.0))]
#[case::an_unsent_failure_hands_everything_back(Outcome::Failed(unsent()), (0.0, 0.0))]
#[tokio::test]
async fn an_attempts_outcome_settles_what_it_reserved(
    #[case] outcome: Outcome,
    #[case] windows: (f64, f64),
) {
    let host = IoHost::new(Some(facts(40, Some(30))), vec![outcome]);
    let router = router(json!({"itpm": 1000, "otpm": 1000}), &host);

    let _ = call(&router, &host).await;

    assert_eq!(
        (
            host.count(LimitKind::Itpm, "10-00").await,
            host.count(LimitKind::Otpm, "10-00").await,
        ),
        (Some(windows.0), Some(windows.1))
    );
}

/// A usage that reported `total` alone.
fn total(total: u64) -> TokensUsed {
    TokensUsed { total, split: None }
}

fn answered(input: u64, output: u64) -> TokensUsed {
    TokensUsed {
        total: input + output,
        split: Some(TokenUsage {
            prompt_tokens: input,
            output: Modalities {
                text: output,
                ..Modalities::default()
            },
            ..TokenUsage::default()
        }),
    }
}

fn cache_read_and_reasoning() -> TokensUsed {
    TokensUsed {
        total: 2584,
        split: Some(TokenUsage {
            prompt_tokens: 2572,
            cache_read: CacheReads {
                text: 2048,
                ..CacheReads::default()
            },
            output: Modalities {
                text: 8,
                ..Modalities::default()
            },
            reasoning: 4,
        }),
    }
}

fn billed(used: TokensUsed) -> AttemptError {
    AttemptError {
        billed_response: Some(Box::new(BilledResponse {
            used,
            tracks_usage: None,
        })),
        ..AttemptError::new(FailureKind::ContentPolicyViolation, Some(400))
    }
}

fn unsent() -> AttemptError {
    AttemptError {
        unsent: true,
        ..AttemptError::new(FailureKind::RateLimit, Some(429))
    }
}

/// A refund goes back to the minute that held the reservation, usage above it to the minute the
/// attempt finished in.
#[rstest]
#[case::under_the_reservation(4, (Some(4.0), None))]
#[case::over_the_reservation(25, (Some(10.0), Some(15.0)))]
#[tokio::test]
async fn a_slow_attempt_charges_usage_above_its_reservation_to_the_minute_it_finished(
    #[case] used: u64,
    #[case] minutes: (Option<f64>, Option<f64>),
) {
    let host = IoHost {
        takes: Duration::from_secs(60),
        ..IoHost::new(
            Some(facts(10, None)),
            vec![Outcome::Served(Some(answered(used, 0)))],
        )
    };
    let router = router(json!({"itpm": 1000}), &host);

    call(&router, &host).await.unwrap();

    assert_eq!(
        (
            host.count(LimitKind::Itpm, "10-00").await,
            host.count(LimitKind::Itpm, "10-01").await,
        ),
        minutes
    );
}

#[tokio::test]
async fn the_attempt_carries_its_reservation_for_the_host_to_hand_back_if_cancelled() {
    let host = IoHost::new(Some(facts(40, Some(30))), vec![]);
    let router = router(json!({"itpm": 1000}), &host);

    call(&router, &host).await.unwrap();

    let carried = host.carried.lock().clone();
    let tokens: Vec<Option<u64>> = carried
        .iter()
        .map(|reservation| {
            reservation
                .as_ref()?
                .input
                .as_ref()
                .map(|taken| taken.tokens)
        })
        .collect();
    assert_eq!(tokens, vec![Some(40)]);
}

#[rstest]
#[case::a_host_without_facts(None, json!({"itpm": 10}))]
#[case::a_deployment_without_io_limits(Some(facts(40, Some(30))), json!({"tpm": 1000}))]
#[tokio::test]
async fn nothing_is_reserved_without_facts_or_limits(
    #[case] facts: Option<IoTokenFacts>,
    #[case] limits: Value,
) {
    let host = IoHost::new(facts, vec![]);
    let router = router(limits, &host);

    call(&router, &host).await.unwrap();

    let carried = host.carried.lock().clone();
    assert_eq!(
        (carried, host.count(LimitKind::Itpm, "10-00").await),
        (vec![None], None)
    );
}

fn opening(input_tokens: u64) -> IoTokenFacts {
    IoTokenFacts {
        opens_socket: true,
        ..facts(input_tokens, None)
    }
}

/// A socket opening admits its first turn rather than reserving it: the turn is charged what it
/// used when it finishes, so nothing is taken now, but the windows it is charged to ride along.
#[rstest]
#[tokio::test]
async fn a_socket_opening_takes_nothing_and_carries_the_windows_its_turns_are_charged_to() {
    let host = IoHost::new(Some(opening(40)), vec![Outcome::Served(None)]);
    let router = router(json!({"itpm": 100, "otpm": 100}), &host);

    call(&router, &host).await.unwrap();

    let carried = host.carried.lock().clone();
    let taken: Vec<(Option<u64>, Option<u64>)> = carried
        .iter()
        .flatten()
        .map(|reservation| {
            (
                reservation.input.as_ref().map(|taken| taken.tokens),
                reservation.output.as_ref().map(|taken| taken.tokens),
            )
        })
        .collect();
    assert_eq!(
        (taken, host.count(LimitKind::Itpm, "10-00").await),
        (vec![(Some(0), Some(0))], None)
    );
}

/// A first turn past an input window that still has room is refused without cooling the
/// deployment down, since a smaller turn fits; past a full output window it cools down.
#[rstest]
#[case::input_past_a_window_with_room(
    LimitKind::Itpm,
    70,
    40,
    "Model rate limit exceeded. ITPM limit=100, current usage=110",
    0
)]
#[case::a_full_output_window(
    LimitKind::Otpm,
    100,
    10,
    "Model rate limit exceeded. OTPM limit=100, current usage=100",
    1
)]
#[tokio::test]
async fn a_socket_opening_is_refused_past_its_windows(
    #[case] filled: LimitKind,
    #[case] used: i64,
    #[case] turn: u64,
    #[case] refusal: &str,
    #[case] cooldowns: usize,
) {
    let host = IoHost::new(Some(opening(turn)), vec![]);
    let router = router_of(
        json!([
            {"model_name": "primary", "litellm_params": {"model": "openai/p1", "itpm": 100, "otpm": 100}, "model_info": {"id": "p1"}},
            {"model_name": "primary", "litellm_params": {"model": "openai/p2", "itpm": 100, "otpm": 100, "order": 2}, "model_info": {"id": "p2"}},
        ]),
        &host,
    );
    host.fill("p1", filled, used).await;
    host.fill("p2", filled, used).await;

    let refused = call(&router, &host).await;
    let cooled = router
        .health(&host.cache)
        .active_cooldowns(&["p1".to_owned(), "p2".to_owned()])
        .await
        .unwrap();

    assert_eq!(
        (refused, cooled.len().min(1)),
        (Err(refusal.to_owned()), cooldowns)
    );
}

/// `admit_io_turn`: a later turn of an open socket is admitted on its own input.
#[rstest]
#[case::room_for_the_turn(30, Ok(Some(0)))]
#[case::the_turn_passes_the_input_window(80, Err(()))]
#[tokio::test]
async fn a_later_turn_is_admitted_on_its_own_input(
    #[case] turn: u64,
    #[case] admitted: Result<Option<u64>, ()>,
) {
    let host = IoHost::new(None, vec![]);
    let router = router(json!({"itpm": 100}), &host);
    host.fill("p1", LimitKind::Itpm, 50).await;

    let turn = router.admit_io_turn(&host.cache, "p1", turn).await;

    assert_eq!(
        turn.map(|reservation| reservation.and_then(|r| r.input.map(|taken| taken.tokens)))
            .map_err(|_| ()),
        admitted
    );
}

#[rstest]
#[tokio::test]
async fn a_deleted_socket_deployment_is_not_admitted() {
    let host = IoHost::new(None, vec![]);
    let router = router(json!({"itpm": 100}), &host);

    let error = router
        .admit_io_turn(&host.cache, "deleted", 1)
        .await
        .unwrap_err();

    assert!(matches!(error, Error::UnknownModel { model } if model == "deleted"));
}

/// A new socket goes to a deployment with room for its first turn, and to any when none has.
#[rstest]
#[case::one_with_room(vec![("p1", 90), ("p2", 0)], vec!["p2"])]
#[case::none_with_room(vec![("p1", 90), ("p2", 90)], vec!["p1", "p2"])]
#[tokio::test]
async fn a_new_socket_goes_to_a_deployment_with_room_for_its_first_turn(
    #[case] used: Vec<(&str, i64)>,
    #[case] kept: Vec<&str>,
) {
    let host = IoHost {
        turn_tokens: Some(40),
        ..IoHost::new(None, vec![])
    };
    let router = router_of(
        json!([
            {"model_name": "primary", "litellm_params": {"model": "openai/p1", "itpm": 100}, "model_info": {"id": "p1"}},
            {"model_name": "primary", "litellm_params": {"model": "openai/p2", "itpm": 100}, "model_info": {"id": "p2"}},
        ]),
        &host,
    );
    for (id, tokens) in used {
        host.fill(id, LimitKind::Itpm, tokens).await;
    }

    let request = RouterRequest {
        model: "primary".to_owned(),
        ..RouterRequest::default()
    };
    let healthy = router
        .healthy(&host, &Op::from("aresponses"), &request)
        .await
        .unwrap();

    let ids: Vec<&str> = healthy.healthy.iter().map(|d| d.id.as_str()).collect();
    assert_eq!(ids, kept);
}
