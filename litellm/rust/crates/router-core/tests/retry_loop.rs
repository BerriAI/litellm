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
    /// The deployment of each attempt, in order.
    asked: Mutex<Vec<String>>,
    cache: InMemoryRouterCache,
    /// A pick of this name is answered this way, as a pre-routing hook reroutes it.
    pre_routes: Option<(&'static str, PreRouted)>,
    /// The retry-skipped ids each pre-routing step was handed, in order.
    pre_route_skips: Mutex<Vec<Vec<String>>>,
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
        self.asked.lock().push(attempt.deployment.id.clone());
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
        _stage: &SelectStage,
        _ctx: &RoutingContext<'_>,
        candidates: Vec<Arc<Deployment>>,
    ) -> Result<Vec<Arc<Deployment>>, Error> {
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

const NO_TOOL_USE: &str = "No endpoints found that support tool use. To learn more about provider routing, visit: https://openrouter.ai/docs/provider-routing";

fn openrouter_404(message: &str) -> AttemptError {
    let body = json!({"error": {"message": message, "code": 404}}).to_string();
    let mut failure = AttemptError::from_provider(404, &body, None);
    failure.outside_deployment = true;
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

/// The group "mixed", with a deployment per id.
fn mixed(ids: &[&str]) -> RouterConfig {
    let model_list: Vec<Value> = ids
        .iter()
        .map(|id| json!({"model_name": "mixed", "litellm_params": {"model": format!("openrouter/{id}")}, "model_info": {"id": id}}))
        .collect();
    serde_json::from_value(json!({ "model_list": model_list })).unwrap()
}

#[rstest]
#[case::tools(NO_TOOL_USE)]
#[case::an_image("No endpoints found that support image input")]
#[case::parameters("No endpoints found that can handle the requested parameters.")]
#[tokio::test]
async fn a_request_openrouter_has_no_provider_for_is_served_by_the_other_deployment(
    #[case] message: &str,
) {
    let host = SleepingHost::failing("mixed", vec![openrouter_404(message)]);
    let router = router(
        mixed(&["a", "b"]),
        json!({"num_retries": 2}),
        Arc::default(),
    );
    let response = router
        .call(&host, Op::from("acompletion"), request_for("mixed"))
        .await
        .unwrap();
    assert_eq!(response.attempted_retries, 1);
    assert_eq!(*host.sleeps.lock(), [Duration::ZERO]);
}

#[rstest]
#[case::retries_off(json!({"num_retries": 0}), Value::Null, Some(1))]
#[case::a_retry_policy_without_404_retries(json!({"num_retries": 2}), json!({"NotFoundErrorRetries": 0}), Some(1))]
#[case::two_retries(json!({"num_retries": 2}), Value::Null, Some(3))]
#[tokio::test]
async fn a_refusal_takes_no_retry_from_the_budget(
    #[case] dynamic: Value,
    #[case] retry_policy: Value,
    #[case] max_retries: Option<u32>,
) {
    let host = SleepingHost::failing("mixed", vec![openrouter_404(NO_TOOL_USE)]);
    let config = RouterConfig {
        retry_policy: serde_json::from_value(retry_policy).unwrap(),
        ..mixed(&["a", "b"])
    };
    let response = router(config, dynamic, Arc::default())
        .call(&host, Op::from("acompletion"), request_for("mixed"))
        .await
        .unwrap();
    assert_eq!(response.attempted_retries, 1);
    assert_eq!(response.max_retries, max_retries);
}

fn copies(ids: &[&str], api_bases: &[Option<&str>]) -> RouterConfig {
    let model_list: Vec<Value> = ids
        .iter()
        .zip(api_bases)
        .map(|(id, api_base)| json!({"model_name": "mixed", "litellm_params": {"model": "openrouter/x/model", "api_base": api_base}, "model_info": {"id": id}}))
        .collect();
    serde_json::from_value(json!({ "model_list": model_list })).unwrap()
}

/// Every copy of a model shares what OpenRouter's providers of it support, while a deployment's
/// own settings or the account behind its key can refuse what another copy serves.
#[rstest]
#[case::the_model_cannot_serve_what_the_caller_sent(NO_TOOL_USE, true, false, 2)]
#[case::with_weighted_failover(NO_TOOL_USE, true, true, 2)]
#[case::the_deployments_own_config_asked_for_it(NO_TOOL_USE, false, false, 0)]
#[case::the_deployment_requires_parameters(
    "No endpoints found that can handle the requested parameters.",
    true,
    false,
    0
)]
#[case::a_provider_preference_no_provider_meets(
    "All providers have been ignored. To change your default ignored providers, visit the settings",
    true,
    false,
    0
)]
#[tokio::test]
async fn a_model_refusal_of_what_the_caller_sent_rules_out_every_copy_of_that_model(
    #[case] message: &str,
    #[case] callers: bool,
    #[case] weighted_failover: bool,
    #[case] unasked: usize,
) {
    let mut refusal = openrouter_404(message);
    refusal.outside_deployment = callers;
    let host = SleepingHost::failing("mixed", vec![refusal; 3]);
    let config = RouterConfig {
        enable_weighted_failover: weighted_failover,
        ..copies(&["a", "b", "c"], &[None, None, None])
    };
    let failed = router(config, json!({"num_retries": 2}), Arc::default())
        .call(&host, Op::from("acompletion"), request_for("mixed"))
        .await;
    assert!(failed.is_err());
    assert_eq!(host.script.lock()[0].1.len(), unasked);
}

fn behind(ids: &[&str], params: &[Value]) -> RouterConfig {
    let model_list: Vec<Value> = ids
        .iter()
        .zip(params)
        .map(|(id, extra)| {
            let mut litellm_params = json!({"model": "openrouter/x/model"});
            litellm_params
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            json!({"model_name": "mixed", "litellm_params": litellm_params, "model_info": {"id": id}})
        })
        .collect();
    serde_json::from_value(json!({ "model_list": model_list })).unwrap()
}

#[rstest]
#[case::another_api_base(
    json!({"api_base": "https://one.test/v1"}),
    json!({"api_base": "https://two.test/v1"})
)]
#[case::another_provider(json!({}), json!({"custom_llm_provider": "together_ai"}))]
#[case::another_openrouter_fallback(json!({}), json!({"extra_body": {"models": ["x/tools-model"]}}))]
#[tokio::test]
async fn the_same_model_behind_another_endpoint_is_still_asked(
    #[case] first: Value,
    #[case] second: Value,
) {
    let host = SleepingHost::failing("mixed", vec![openrouter_404(NO_TOOL_USE)]);
    let config = behind(&["a", "b"], &[first, second]);
    let response = router(config, json!({"num_retries": 2}), Arc::default())
        .call(&host, Op::from("acompletion"), request_for("mixed"))
        .await
        .unwrap();
    assert_eq!(response.attempted_retries, 1);
}

#[rstest]
#[tokio::test]
async fn copies_under_other_keys_and_limits_are_one_model() {
    let host = SleepingHost::failing("mixed", vec![openrouter_404(NO_TOOL_USE); 2]);
    let config = behind(
        &["a", "b"],
        &[
            json!({"api_key": "first", "rpm": 10}),
            json!({"api_key": "second", "timeout": 120}),
        ],
    );
    let failed = router(config, json!({"num_retries": 2}), Arc::default())
        .call(&host, Op::from("acompletion"), request_for("mixed"))
        .await;
    assert!(failed.is_err());
    assert_eq!(host.script.lock()[0].1.len(), 1);
}

/// Each deployment is asked once: the scripted fourth attempt would succeed.
#[rstest]
#[case::a_lone_deployment(&["a"], json!({"num_retries": 5}), Value::Null, 0)]
#[case::every_deployment_refuses(&["a", "b", "c"], json!({"num_retries": 1}), Value::Null, 2)]
#[case::a_retry_policy_grants_more(&["a", "b", "c"], json!({}), json!({"DefaultRetries": 5}), 2)]
#[case::a_retry_policy_without_404_retries(&["a", "b", "c"], json!({"num_retries": 5}), json!({"NotFoundErrorRetries": 0}), 2)]
#[case::no_retries(&["a", "b", "c"], json!({"num_retries": 0}), Value::Null, 2)]
#[tokio::test]
async fn a_request_openrouter_has_no_provider_for_is_raised_once_every_deployment_refused(
    #[case] ids: &[&str],
    #[case] dynamic: Value,
    #[case] retry_policy: Value,
    #[case] retries: usize,
) {
    let host = SleepingHost::failing("mixed", vec![openrouter_404(NO_TOOL_USE); ids.len()]);
    let config = RouterConfig {
        retry_policy: serde_json::from_value(retry_policy).unwrap(),
        ..mixed(ids)
    };
    let failed = router(config, dynamic, Arc::default())
        .call(&host, Op::from("acompletion"), request_for("mixed"))
        .await;
    assert!(failed.is_err());
    assert_eq!(*host.sleeps.lock(), vec![Duration::ZERO; retries]);
}

#[rstest]
#[tokio::test]
async fn a_request_openrouter_has_no_provider_for_reaches_the_last_deployment_past_the_budget() {
    let host = SleepingHost::failing("mixed", vec![openrouter_404(NO_TOOL_USE); 4]);
    let config = mixed(&["a", "b", "c", "d", "e"]);
    let response = router(config, json!({"num_retries": 1}), Arc::default())
        .call(&host, Op::from("acompletion"), request_for("mixed"))
        .await
        .unwrap();
    assert_eq!(response.attempted_retries, 4);
    assert_eq!(response.max_retries, Some(5));
}

/// A deployment that refused is not asked again for the request, whatever the others fail with.
#[rstest]
#[case::a_rate_limit(FailureKind::RateLimit, 429, false, 0)]
#[case::a_server_error(FailureKind::InternalServer, 500, false, 1)]
#[case::a_server_error_with_weighted_failover(FailureKind::InternalServer, 500, true, 1)]
#[tokio::test]
async fn the_failure_of_the_last_deployment_is_the_answer_after_a_refusal(
    #[case] kind: FailureKind,
    #[case] status: u16,
    #[case] weighted_failover: bool,
    #[case] retries_on_the_last: usize,
) {
    let config = RouterConfig {
        enable_weighted_failover: weighted_failover,
        ..mixed(&["a", "b"])
    };
    let last = AttemptError::new(kind, Some(status));
    let host = SleepingHost::failing(
        "mixed",
        vec![
            openrouter_404(NO_TOOL_USE),
            last.clone(),
            last.clone(),
            last,
        ],
    );
    let failed = router(config, json!({"num_retries": 1}), Arc::default())
        .call(&host, Op::from("acompletion"), request_for("mixed"))
        .await
        .unwrap_err();
    let asked = host.asked.lock().clone();
    assert_eq!(asked.len(), 2 + retries_on_the_last);
    assert!(!asked[1..].contains(&asked[0]));
    assert_eq!(failed.error.attempt().unwrap().status, Some(status));
}

#[rstest]
#[tokio::test]
async fn a_hook_that_insists_on_a_deployment_that_refused_ends_with_the_budget() {
    let router = router(
        mixed(&["a", "b"]),
        json!({"num_retries": 1}),
        Arc::default(),
    );
    let stubborn = router.registry().deployment("a").unwrap();
    let host = SleepingHost {
        pre_routes: Some(("mixed", PreRouted::Deployment(stubborn))),
        ..SleepingHost::failing("mixed", vec![openrouter_404(NO_TOOL_USE); 50])
    };
    let request = RouterRequest {
        pre_routes: true,
        ..request_for("mixed")
    };
    let failed = router.call(&host, Op::from("acompletion"), request).await;
    assert!(failed.is_err());
    assert_eq!(host.asked.lock().len(), 3);
}

/// Every attempt fails, and the script shows how many were made.
#[rstest]
#[case::in_one_order(json!([1, 1, 1]))]
#[case::in_two_orders(json!([1, 1, 2]))]
#[tokio::test]
async fn weighted_failover_does_not_ask_a_deployment_that_refused_again(#[case] orders: Value) {
    let model_list: Vec<Value> = ["a", "b", "c"]
        .iter()
        .zip(orders.as_array().unwrap())
        .map(|(id, order)| json!({"model_name": "mixed", "litellm_params": {"model": format!("openrouter/{id}"), "order": order}, "model_info": {"id": id}}))
        .collect();
    let config: RouterConfig = serde_json::from_value(json!({
        "model_list": model_list,
        "enable_weighted_failover": true,
    }))
    .unwrap();
    let host = SleepingHost::failing("mixed", vec![openrouter_404(NO_TOOL_USE); 10]);
    let failed = router(config, json!({"num_retries": 3}), Arc::default())
        .call(&host, Op::from("acompletion"), request_for("mixed"))
        .await;
    assert!(failed.is_err());
    assert_eq!(host.script.lock()[0].1.len(), 7);
}

#[rstest]
#[tokio::test]
async fn a_refusal_leaves_the_retries_of_other_failures_as_configured() {
    let host = SleepingHost::failing(
        "mixed",
        vec![openrouter_404(NO_TOOL_USE), server_error(), server_error()],
    );
    let config = mixed(&["a", "b", "c", "d", "e"]);
    let failed = router(config, json!({"num_retries": 1}), Arc::default())
        .call(&host, Op::from("acompletion"), request_for("mixed"))
        .await;
    assert!(failed.is_err());
    assert_eq!(host.script.lock()[0].1.len(), 0);
}

#[rstest]
#[tokio::test]
async fn a_request_openrouter_has_no_provider_for_goes_on_to_the_next_order() {
    let config: RouterConfig = serde_json::from_value(json!({"model_list": [
        {"model_name": "mixed", "litellm_params": {"model": "openrouter/a", "order": 1}, "model_info": {"id": "a"}},
        {"model_name": "mixed", "litellm_params": {"model": "openrouter/b", "order": 2}, "model_info": {"id": "b"}},
    ]}))
    .unwrap();
    let host = SleepingHost::failing("mixed", vec![openrouter_404(NO_TOOL_USE)]);
    let response = router(config, json!({"num_retries": 2}), Arc::default())
        .call(&host, Op::from("acompletion"), request_for("mixed"))
        .await
        .unwrap();
    assert_eq!(response.deployment_id, "b");
    assert_eq!(*host.asked.lock(), ["a", "b"]);
}

#[rstest]
#[tokio::test]
async fn a_model_openrouter_does_not_serve_is_not_retried() {
    let host = SleepingHost::failing(
        "mixed",
        vec![openrouter_404(
            "No endpoints found for example/retired-model.",
        )],
    );
    let router = router(
        mixed(&["a", "b"]),
        json!({"num_retries": 2}),
        Arc::default(),
    );
    let failed = router
        .call(&host, Op::from("acompletion"), request_for("mixed"))
        .await;
    assert!(failed.is_err());
    assert!(host.sleeps.lock().is_empty());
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

/// The origin of the stream `router` opened for a request to "mixed", which failed later.
async fn opened_stream(router: &Router, host: &SleepingHost) -> StreamOrigin {
    router
        .call(host, Op::from("acompletion"), request_for("mixed"))
        .await
        .unwrap()
        .origin
}

#[rstest]
#[tokio::test]
async fn a_refusal_before_a_stream_leaves_the_streams_own_retries() {
    let host = SleepingHost::failing("mixed", vec![openrouter_404(NO_TOOL_USE)]);
    let router = router(
        mixed(&["a", "b", "c"]),
        json!({"num_retries": 1}),
        Arc::default(),
    );
    let origin = opened_stream(&router, &host).await;
    let request = request_for("mixed");
    assert!(router.stream_policy(&request, &origin, None).can_retry);
    let response = router
        .retry_stream(
            &host,
            Op::from("acompletion"),
            request,
            origin,
            server_error(),
        )
        .await
        .unwrap();
    let asked = host.asked.lock().clone();
    assert_eq!(asked.len(), 3);
    assert!(!asked[1..].contains(&asked[0]));
    assert!(
        !router
            .stream_policy(&request_for("mixed"), &response.origin, None)
            .can_retry
    );
}

/// The stream's retry goes on past the deployments that refuse the request, each asked once.
#[rstest]
#[case::the_last_one_serves(&["a", "b", "c", "d"], true)]
#[case::every_other_one_refuses(&["a", "b", "c"], false)]
#[tokio::test]
async fn a_streams_retry_goes_on_after_a_refusal(#[case] ids: &[&str], #[case] served: bool) {
    let host = SleepingHost::default();
    let config = RouterConfig {
        cooldown_time: Some(60.0),
        ..mixed(ids)
    };
    let router = router(config, json!({"num_retries": 1}), Arc::default());
    let origin = opened_stream(&router, &host).await;
    let first = host.asked.lock()[0].clone();
    host.script.lock().push((
        "mixed".to_owned(),
        vec![openrouter_404(NO_TOOL_USE); 2].into(),
    ));
    let excluded = RouterRequest {
        excluded_ids: vec![first],
        ..request_for("mixed")
    };
    let outcome = router
        .retry_stream(
            &host,
            Op::from("acompletion"),
            excluded,
            origin,
            server_error(),
        )
        .await;
    assert_eq!(outcome.is_ok(), served);
    let asked = host.asked.lock().clone();
    let distinct: std::collections::BTreeSet<&String> = asked.iter().collect();
    assert_eq!(asked.len(), distinct.len());
    assert_eq!(asked.len(), ids.len());
}

#[rstest]
#[tokio::test]
async fn a_streams_retries_end_without_a_wait_once_every_deployment_refused() {
    let host = SleepingHost::default();
    let config = RouterConfig {
        retry_policy: serde_json::from_value(json!({"DefaultRetries": 6})).unwrap(),
        ..mixed(&["a", "b"])
    };
    let router = router(config, json!({}), Arc::default());
    let origin = opened_stream(&router, &host).await;
    host.script.lock().push((
        "mixed".to_owned(),
        vec![openrouter_404(NO_TOOL_USE); 2].into(),
    ));
    let failed = router
        .retry_stream(
            &host,
            Op::from("acompletion"),
            request_for("mixed"),
            origin,
            server_error(),
        )
        .await;
    assert!(failed.is_err());
    assert_eq!(*host.sleeps.lock(), [Duration::ZERO; 2]);
}

#[rstest]
#[tokio::test]
async fn the_failover_of_a_cut_stream_does_not_ask_a_deployment_that_refused() {
    let config = RouterConfig {
        enable_weighted_failover: true,
        ..mixed(&["a", "b", "c"])
    };
    let host = SleepingHost::failing("mixed", vec![openrouter_404(NO_TOOL_USE)]);
    let router = router(config, json!({"num_retries": 1}), Arc::default());
    let origin = opened_stream(&router, &host).await;
    host.script.lock()[0]
        .1
        .extend(vec![server_error(), server_error(), server_error()]);
    let failed = router
        .take_over_stream(&request_for("mixed"), &origin, &server_error())
        .unwrap()
        .run(&host, Op::from("acompletion"))
        .await;
    assert!(failed.is_err());
    let asked = host.asked.lock().clone();
    assert!(!asked[1..].contains(&asked[0]), "{asked:?}");
}
