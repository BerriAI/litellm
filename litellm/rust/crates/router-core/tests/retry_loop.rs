//! The unary retry loop and the stream retry loop end to end against a scripted host: what each
//! sleeps, draws and falls back to around the retry step they share.

use std::{
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use litellm_router_core::{
    Attempt, AttemptError, AttemptFailure, Deployment, Error, FailureKind, InMemoryRouterCache, Op,
    PreRoute, PreRouted, Randomness, Router, RouterConfig, RouterDynamicConfig, RouterEvent,
    RouterHost, RouterRequest, RoutingContext, SelectStage, Served, call::StreamOrigin,
};
use parking_lot::Mutex;
use rstest::rstest;
use serde_json::{Value, json};

/// Fails the scripted attempts of each model group in turn and keeps every sleep it was asked for.
#[derive(Default)]
struct SleepingHost {
    script: Mutex<Vec<(String, VecDeque<AttemptError>)>>,
    sleeps: Mutex<Vec<Duration>>,
    cache: InMemoryRouterCache,
    /// A pick of this name is answered this way, as a pre-routing hook reroutes it.
    pre_routes: Option<(&'static str, PreRouted)>,
    /// The retry-skipped ids each pre-routing step was handed, in order.
    pre_route_skips: Mutex<Vec<Vec<String>>>,
    /// The deployments that declare a requested capability false.
    lacking_ids: &'static [&'static str],
}

impl SleepingHost {
    fn failing(group: &str, failures: Vec<AttemptError>) -> Self {
        Self {
            script: Mutex::new(vec![(group.to_owned(), failures.into())]),
            ..Self::default()
        }
    }
}

impl RouterHost for SleepingHost {
    type Response = String;
    type Failure = ();
    type Cache = InMemoryRouterCache;

    async fn attempt(&self, attempt: &Attempt) -> Result<Served<String>, AttemptFailure<()>> {
        let next = self
            .script
            .lock()
            .iter_mut()
            .find(|(group, _)| *group == attempt.model_group)
            .and_then(|(_, failures)| failures.pop_front());
        match next {
            Some(facts) => Err(AttemptFailure::Failed { facts, raised: () }),
            None => Ok(Served::new(attempt.deployment.id.clone(), 10)),
        }
    }

    async fn select(
        &self,
        stage: &SelectStage,
        _ctx: &RoutingContext<'_>,
        candidates: Vec<Arc<Deployment>>,
    ) -> Result<Vec<Arc<Deployment>>, Error> {
        if matches!(stage, SelectStage::LacksCapabilities { .. }) {
            return Ok(candidates
                .into_iter()
                .filter(|deployment| self.lacking_ids.contains(&deployment.id.as_str()))
                .collect());
        }
        Ok(candidates)
    }

    async fn pre_route(&self, pre_route: &PreRoute<'_>) -> Result<Option<PreRouted>, Error> {
        self.pre_route_skips
            .lock()
            .push(pre_route.skipped_ids.to_vec());
        Ok(self
            .pre_routes
            .as_ref()
            .filter(|(name, _)| *name == pre_route.name)
            .map(|(_, routed)| routed.clone()))
    }

    async fn allow_fallback(&self, _target: &str) -> Result<bool, AttemptError> {
        Ok(true)
    }

    async fn sleep(&self, duration: Duration) {
        self.sleeps.lock().push(duration);
    }

    fn observe(&self, _event: &RouterEvent) {}

    fn cache(&self) -> &InMemoryRouterCache {
        &self.cache
    }
}

/// Answers every draw with a half and counts them.
#[derive(Default)]
struct CountedDraws(AtomicUsize);

impl Randomness for CountedDraws {
    fn next_f64(&self) -> f64 {
        self.0.fetch_add(1, Ordering::Relaxed);
        0.5
    }
}

/// Three groups of one deployment each.
fn lone_groups() -> RouterConfig {
    serde_json::from_value(json!({
        "model_list": [
            {"model_name": "solo", "litellm_params": {"model": "openai/s"}, "model_info": {"id": "s1"}},
            {"model_name": "backup", "litellm_params": {"model": "anthropic/b"}, "model_info": {"id": "b1"}},
            {"model_name": "context", "litellm_params": {"model": "anthropic/c"}, "model_info": {"id": "c1"}},
        ]
    }))
    .unwrap()
}

fn router(config: RouterConfig, dynamic: Value, draws: Arc<CountedDraws>) -> Router {
    let dynamic: RouterDynamicConfig = serde_json::from_value(dynamic).unwrap();
    Router::builder(config, dynamic)
        .randomness(draws)
        .build()
        .unwrap()
}

fn request_for(model: &str) -> RouterRequest {
    RouterRequest {
        model: model.to_owned(),
        ..RouterRequest::default()
    }
}

/// The origin of a stream `solo` served, as the host hands it back.
fn stream_from_solo() -> StreamOrigin {
    serde_json::from_value(json!({"group": "solo"})).unwrap()
}

fn server_error() -> AttemptError {
    AttemptError::new(FailureKind::InternalServer, Some(500))
}

fn unsupported_endpoint() -> AttemptError {
    let mut failure = AttemptError::new(FailureKind::Declined, Some(400));
    failure.classes = ["UnsupportedEndpointError".into(), "BadRequestError".into()].into();
    failure
}

fn document_fetch() -> AttemptError {
    let mut failure = AttemptError::new(FailureKind::Declined, Some(400));
    failure.classes = ["DocumentFetchError".into(), "BadRequestError".into()].into();
    failure.names_provider = true;
    failure
}

/// A half of the 0.75 second jitter, which every sleep of these tests takes.
const HALF_JITTER: Duration = Duration::from_millis(375);

#[tokio::test]
async fn a_lone_deployments_retry_waits_at_least_the_routers_retry_after() {
    let host = SleepingHost::failing("solo", vec![server_error()]);
    let config = RouterConfig {
        retry_after: 3.0,
        ..lone_groups()
    };
    let router = router(config, json!({"num_retries": 1}), Arc::default());
    let response = router
        .call(&host, Op::from("acompletion"), request_for("solo"))
        .await
        .unwrap();
    assert_eq!(response.attempted_retries, 1);
    assert_eq!(*host.sleeps.lock(), [Duration::from_secs(3) + HALF_JITTER]);
}

/// The retry count leaves out a deployment the request cannot use, so the lone capable one waits
/// before its retry instead of retrying at once as a group of two would.
#[rstest]
#[case::without_a_capability(Vec::new(), Duration::ZERO)]
#[case::with_a_capability(vec!["supports_persistent_reasoning".to_owned()], Duration::from_millis(500) + HALF_JITTER)]
#[tokio::test]
async fn the_retry_count_leaves_out_the_deployments_that_lack_a_requested_capability(
    #[case] requested_capabilities: Vec<String>,
    #[case] slept: Duration,
) {
    let config = serde_json::from_value(json!({"model_list": [
        {"model_name": "pair", "litellm_params": {"model": "openai/a"}, "model_info": {"id": "p1"}},
        {"model_name": "pair", "litellm_params": {"model": "openai/b"}, "model_info": {"id": "p2"}},
    ]}))
    .unwrap();
    let host = SleepingHost {
        lacking_ids: &["p1"],
        ..SleepingHost::failing("pair", vec![server_error()])
    };
    let router = router(config, json!({"num_retries": 1}), Arc::default());
    let request = RouterRequest {
        requested_capabilities,
        ..request_for("pair")
    };
    let response = router
        .call(&host, Op::from("aresponses"), request)
        .await
        .unwrap();
    assert_eq!(response.attempted_retries, 1);
    assert_eq!(*host.sleeps.lock(), [slept]);
}

#[tokio::test]
async fn the_unary_loop_sleeps_once_more_after_its_last_failed_retry() {
    let host = SleepingHost::failing("solo", vec![server_error(), server_error()]);
    let router = router(lone_groups(), json!({"num_retries": 1}), Arc::default());
    let failed = router
        .call(&host, Op::from("acompletion"), request_for("solo"))
        .await;
    assert!(failed.is_err());
    assert_eq!(
        *host.sleeps.lock(),
        [
            Duration::from_millis(500) + HALF_JITTER,
            Duration::from_secs(1) + HALF_JITTER
        ]
    );
}

#[rstest]
#[tokio::test]
async fn a_lone_deployment_retries_a_document_it_could_not_fetch() {
    let host = SleepingHost::failing("solo", vec![document_fetch(), document_fetch()]);
    let router = router(lone_groups(), json!({"num_retries": 2}), Arc::default());
    let response = router
        .call(&host, Op::from("aocr"), request_for("solo"))
        .await
        .unwrap();
    assert_eq!(response.attempted_retries, 2);
    assert_eq!(
        *host.sleeps.lock(),
        [
            Duration::from_millis(500) + HALF_JITTER,
            Duration::from_secs(1) + HALF_JITTER
        ]
    );
}

#[rstest]
#[tokio::test]
async fn a_document_that_stays_unreachable_falls_back_with_unsupported_params_fallbacks_off() {
    let host = SleepingHost::failing("solo", vec![document_fetch()]);
    let config = RouterConfig {
        fallback_on_unsupported_params: Some(false),
        ..lone_groups()
    };
    let router = router(
        config,
        json!({"num_retries": 0, "fallbacks": [{"solo": ["backup"]}]}),
        Arc::default(),
    );
    let response = router
        .call(&host, Op::from("aocr"), request_for("solo"))
        .await
        .unwrap();
    assert_eq!(response.deployment_id, "b1");
}

#[tokio::test]
async fn a_streams_retries_end_without_a_last_sleep() {
    let host = SleepingHost::failing("solo", vec![server_error()]);
    let router = router(lone_groups(), json!({"num_retries": 1}), Arc::default());
    let origin = stream_from_solo();
    let failed = router
        .retry_stream(
            &host,
            Op::from("acompletion"),
            request_for("solo"),
            origin,
            server_error(),
        )
        .await;
    assert!(failed.is_err());
    assert_eq!(
        *host.sleeps.lock(),
        [Duration::from_millis(500) + HALF_JITTER]
    );
}

/// Nothing but a retry policy retries a wrong key on a lone deployment.
#[rstest]
#[case::a_policy_that_names_the_failure(json!({"AuthenticationErrorRetries": 1}), Some(1))]
#[case::no_policy(Value::Null, None)]
#[tokio::test]
async fn a_retry_policy_retries_a_stream_nothing_else_would(
    #[case] retry_policy: Value,
    #[case] retried: Option<u32>,
) {
    let host = SleepingHost::default();
    let config = RouterConfig {
        retry_policy: serde_json::from_value(retry_policy).unwrap(),
        ..lone_groups()
    };
    let router = router(config, json!({"num_retries": 1}), Arc::default());
    let origin = stream_from_solo();
    let outcome = router
        .retry_stream(
            &host,
            Op::from("acompletion"),
            request_for("solo"),
            origin,
            AttemptError::new(FailureKind::Authentication, Some(401)),
        )
        .await
        .map(|response| response.attempted_retries);
    assert_eq!(outcome.ok(), retried);
}

/// A hook reroutes `context` to `solo`, whose chain names itself first: the level skips the group
/// that just failed and goes on to the next target.
#[tokio::test]
async fn a_rerouted_level_skips_a_fallback_to_the_group_it_was_routed_to() {
    let host = SleepingHost {
        pre_routes: Some(("context", PreRouted::Model("solo".to_owned()))),
        ..SleepingHost::failing("solo", vec![server_error()])
    };
    let router = router(
        lone_groups(),
        json!({"num_retries": 0, "fallbacks": [{"solo": ["solo", "backup"]}]}),
        Arc::default(),
    );
    let request = RouterRequest {
        pre_routes: true,
        ..request_for("context")
    };
    let response = router
        .call(&host, Op::from("acompletion"), request)
        .await
        .map(|response| (response.deployment_id, response.attempted_fallbacks));
    assert_eq!(response.ok(), Some(("b1".to_owned(), 1)));
}

/// The pre-routing step before a retry names the deployment whose 400 the retry does not go back
/// to, after the ids the request itself asked to skip.
#[rstest]
#[case::nothing_skipped_by_the_request(&[], &["p1"])]
#[case::the_request_skips_one_already(&["p2"], &["p2", "p1"])]
#[case::the_request_skips_the_other_one(&["p1"], &["p1", "p2"])]
#[tokio::test]
async fn pre_routing_before_a_retry_names_the_deployment_that_refused(
    #[case] requested: &[&str],
    #[case] before_the_retry: &[&str],
) {
    let host = SleepingHost::failing(
        "pair",
        vec![AttemptError::new(FailureKind::BadRequest, Some(400))],
    );
    let config: RouterConfig = serde_json::from_value(json!({
        "model_list": [
            {"model_name": "pair", "litellm_params": {"model": "openai/p"}, "model_info": {"id": "p1"}},
            {"model_name": "pair", "litellm_params": {"model": "openai/p"}, "model_info": {"id": "p2"}},
        ],
        "routing_strategy": "least-busy",
        "retry_policy": {"BadRequestErrorRetries": 1},
    }))
    .unwrap();
    let request = RouterRequest {
        pre_routes: true,
        retry_skipped_ids: requested.iter().map(|id| (*id).to_owned()).collect(),
        ..request_for("pair")
    };
    let served = router(config, json!({"num_retries": 1}), Arc::default())
        .call(&host, Op::from("acompletion"), request)
        .await;
    assert!(served.is_ok());
    let skips = host.pre_route_skips.lock().clone();
    assert_eq!(
        skips,
        [
            requested
                .iter()
                .map(|id| (*id).to_owned())
                .collect::<Vec<_>>(),
            before_the_retry.iter().map(|id| (*id).to_owned()).collect(),
        ]
    );
}

/// The draws of a call on `solo` that falls back to `backup`, and of plain calls on each.
async fn draws_falling_back_and_served(failure: AttemptError, num_retries: u32) -> (usize, usize) {
    let dynamic = json!({"num_retries": num_retries, "fallbacks": [{"solo": ["backup"]}]});
    let op = || Op::from("acompletion");

    let falling_back = Arc::new(CountedDraws::default());
    let host = SleepingHost::failing("solo", vec![failure]);
    let fell_back = router(lone_groups(), dynamic.clone(), falling_back.clone())
        .call(&host, op(), request_for("solo"))
        .await
        .unwrap();
    assert_eq!(
        (fell_back.deployment_id.as_str(), host.sleeps.lock().len()),
        ("b1", 0)
    );

    let served = Arc::new(CountedDraws::default());
    let host = SleepingHost::default();
    let router = router(lone_groups(), dynamic, served.clone());
    router.call(&host, op(), request_for("solo")).await.unwrap();
    router
        .call(&host, op(), request_for("backup"))
        .await
        .unwrap();

    (
        falling_back.0.load(Ordering::Relaxed),
        served.0.load(Ordering::Relaxed),
    )
}

/// A level that gives up before any sleep draws no jitter, so the picks after it draw what they
/// would have drawn without the failure.
#[rstest]
#[case::its_budget_grants_no_retry(server_error(), 0)]
#[case::every_deployment_refused_the_endpoint(unsupported_endpoint(), 2)]
#[tokio::test]
async fn a_level_that_gives_up_without_sleeping_draws_only_what_its_picks_draw(
    #[case] failure: AttemptError,
    #[case] num_retries: u32,
) {
    let (falling_back, served) = draws_falling_back_and_served(failure, num_retries).await;
    assert_eq!(falling_back, served);
}
