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
            outcomes: Mutex::new(outcomes.into()),
            takes: Duration::ZERO,
            clock: Arc::new(AtomicU64::new(TEN_O_CLOCK)),
            cache: InMemoryRouterCache::default(),
            carried: Mutex::default(),
        }
    }

    async fn count(&self, kind: LimitKind, window: &str) -> Option<f64> {
        let counter = LimitCounter {
            deployment_id: "p1".to_owned(),
            model: "openai/p1".to_owned(),
            kind,
            window: window.to_owned(),
        };
        self.cache.limit_usage(&counter, f64::MAX).await.unwrap()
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
    let config: RouterConfig = serde_json::from_value(json!({
        "model_list": [{"model_name": "primary", "litellm_params": params, "model_info": {"id": "p1"}}],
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
