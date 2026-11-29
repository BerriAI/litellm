//! Recording off a call's `StandardLoggingPayload`: the host hands the logger the payload it built
//! for the hook and the few facts only its call record holds (the outcome, the deployment, the
//! logged model group, the timing base, the routed model). The gateway has the contract fields the
//! proxy's `derivations.py` reads off the payload read here, and the Python proxy hands over the ones
//! `derivations.py` read, so both record a call through the same steps from those fields on.

use std::time::{SystemTime, UNIX_EPOCH};

use litellm_callbacks::{CallbackError, Field, FieldSet, HookInput};
use litellm_python_compat::truthy::json_truthy;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::{
    Attempt, AttemptFacts, Event, HostFacts, Moment, Prometheus, READS,
    labels::{LabelValues, Settings},
    logged,
    ops::{self, DeploymentFailure, DeploymentState, OpFacts, ProxyFailure},
    store::OVERFLOW_LABEL_VALUE,
};

/// What an ended attempt is read from: the contract fields, and the payload they are read off.
pub fn attempt_reads() -> FieldSet {
    let reads: Vec<Field> = READS
        .into_iter()
        .chain([Field::StandardLoggingPayload])
        .collect();
    FieldSet::of(&reads)
}

/// What a failed call's failure hook is read from: the payload, the status the call is answered
/// with, and the model the client asked for.
pub fn failure_reads() -> FieldSet {
    FieldSet::of(&[Field::StandardLoggingPayload, Field::Error, Field::Model])
}

impl Prometheus {
    /// Records the attempt `input` ends, read as the logger reads it: what the logging payload
    /// logs of it, and of the deployment and its group what the request's params hold.
    pub fn attempt_ended(
        &self,
        input: &HookInput,
        settings: &Settings,
    ) -> Result<(), CallbackError> {
        let Some(payload) = input.fields.raw(Field::StandardLoggingPayload)?.cloned() else {
            return Ok(());
        };
        let mut fields = input.fields.clone();
        logged::derive(&payload, &mut fields);
        self.recorded(
            &HookInput {
                hook: input.hook,
                fields,
                call: input.call.clone(),
            },
            &payload,
            settings,
            now(),
            Some(routed_model(&payload)),
        )
    }

    /// Records the attempt `input` ends with the contract fields the host read off the payload
    /// itself, as the Python proxy reads them in `derivations.py`, at the host's `now`.
    pub fn derived_attempt_ended(
        &self,
        input: &HookInput,
        settings: &Settings,
        now: Moment,
    ) -> Result<(), CallbackError> {
        let Some(payload) = input.fields.raw(Field::StandardLoggingPayload)? else {
            return Ok(());
        };
        self.recorded(input, payload, settings, now, None)
    }

    fn recorded(
        &self,
        input: &HookInput,
        payload: &Value,
        settings: &Settings,
        now: Moment,
        model: Option<&str>,
    ) -> Result<(), CallbackError> {
        let Some((outcome, mut facts)) =
            AttemptFacts::read(input, host_facts(payload, settings, now))?
        else {
            return Ok(());
        };
        if let Some(model) = model {
            facts.model = Value::from(model);
        }
        if facts.is_cache_hit.is_none() {
            facts.is_cache_hit = cache_hit(payload);
        }
        let Some(event) = Event::of(outcome) else {
            return Ok(());
        };
        self.run(&Attempt { event, facts })
            .map_err(CallbackError::from)
    }

    /// `set_llm_deployment_failure_metrics` of the failed attempt `input` ends, read off its
    /// payload: the deployment the call was routed to is marked as in a partial outage, and its
    /// failure and its request are counted. A call refused before it was routed is counted with
    /// the deployment's labels empty. The Python proxy resolves these labels off the request
    /// itself, so only the gateway records them here.
    pub fn deployment_failed(
        &self,
        input: &HookInput,
        settings: &Settings,
        is_recognized: &Recognized,
    ) -> Result<(), CallbackError> {
        let Some(payload) = input.fields.raw(Field::StandardLoggingPayload)? else {
            return Ok(());
        };
        let failed = input
            .fields
            .raw(Field::Outcome)?
            .is_some_and(|outcome| outcome == "failure");
        if !failed {
            return Ok(());
        }
        let metadata = &payload["metadata"];
        let information = &payload["error_information"];
        let model = routed_model(payload);
        let model_group = &payload["model_group"];
        let model_id = &payload["model_id"];
        let is_selected = json_truthy(model_id);
        let provider = or_empty(&payload["custom_llm_provider"]);
        let mut values = Map::from_iter([
            (
                "exception_status".to_owned(),
                information["error_code"].clone(),
            ),
            ("exception_class".to_owned(), exception_class(information)),
            (
                "hashed_api_key".to_owned(),
                metadata["user_api_key_hash"].clone(),
            ),
            (
                "api_key_alias".to_owned(),
                metadata["user_api_key_alias"].clone(),
            ),
            (
                "user_email".to_owned(),
                metadata["user_api_key_user_email"].clone(),
            ),
            ("team".to_owned(), metadata["user_api_key_team_id"].clone()),
            (
                "team_alias".to_owned(),
                metadata["user_api_key_team_alias"].clone(),
            ),
            ("tags".to_owned(), payload["request_tags"].clone()),
            (
                "client_ip".to_owned(),
                metadata["requester_ip_address"].clone(),
            ),
            ("user_agent".to_owned(), metadata["user_agent"].clone()),
        ]);
        let deployment = match is_selected {
            true => [
                Value::from(model),
                model_id.clone(),
                payload["api_base"].clone(),
                provider.clone(),
                if json_truthy(model_group) {
                    model_group.clone()
                } else {
                    Value::from(model)
                },
                model_group.clone(),
            ],
            false => {
                let requested = match model {
                    "" => model_group,
                    model => &Value::from(model),
                };
                [
                    Value::from(""),
                    Value::from(""),
                    Value::from(""),
                    Value::from(""),
                    or_empty(&bounded(requested, is_recognized)),
                    bounded(model_group, is_recognized),
                ]
            }
        };
        let names = [
            "litellm_model_name",
            "model_id",
            "api_base",
            "api_provider",
            "requested_model",
            "model_group",
        ];
        values.extend(names.into_iter().map(str::to_owned).zip(deployment));
        if is_selected {
            self.record_op(
                settings,
                &OpFacts::DeploymentState(DeploymentState {
                    litellm_model_name: Value::from(model),
                    model_id: model_id.clone(),
                    api_base: payload["api_base"].clone(),
                    api_provider: provider,
                    state: Value::from(1),
                }),
            )?;
        }
        self.record_op(
            settings,
            &OpFacts::DeploymentFailure(DeploymentFailure {
                values: LabelValues::from_enum(&values),
                has_exception: true,
                refused_prompt: false,
            }),
        )
    }

    /// `async_post_call_failure_hook`: the call the proxy answered with an error is counted as
    /// failed and as a request, labelled with the status it was answered with and the client's
    /// address and user agent the proxy stamped on the request's metadata.
    pub fn post_call_failure(
        &self,
        input: &HookInput,
        settings: &Settings,
        is_recognized: &Recognized,
    ) -> Result<(), CallbackError> {
        let Some(payload) = input.fields.raw(Field::StandardLoggingPayload)? else {
            return Ok(());
        };
        let metadata = &payload["metadata"];
        let information = &payload["error_information"];
        let status = input
            .fields
            .raw(Field::Error)?
            .map(|error| error["status_code"].clone())
            .filter(|status| !status.is_null())
            .map_or_else(
                || information["error_code"].clone(),
                |status| Value::from(status.to_string()),
            );
        let status = match status {
            Value::String(status) => status,
            _ => "None".to_owned(),
        };
        let requested = input
            .fields
            .raw(Field::Model)?
            .cloned()
            .unwrap_or_else(|| Value::from(""));
        let values = json!({
            "end_user": metadata["user_api_key_end_user_id"],
            "user": metadata["user_api_key_user_id"],
            "user_email": metadata["user_api_key_user_email"],
            "hashed_api_key": if status == "401" { &Value::Null } else { &metadata["user_api_key_hash"] },
            "api_key_alias": metadata["user_api_key_alias"],
            "team": metadata["user_api_key_team_id"],
            "team_alias": metadata["user_api_key_team_alias"],
            "org_id": metadata["user_api_key_org_id"],
            "org_alias": metadata["user_api_key_org_alias"],
            "requested_model": bounded(&requested, is_recognized),
            "status_code": status,
            "exception_status": status,
            "exception_class": exception_class(information),
            "rate_limit_category": information["error_rate_limit_category"],
            "rate_limit_type": information["error_rate_limit_type"],
            "tags": payload["request_tags"],
            "route": metadata["user_api_key_request_route"],
            "client_ip": metadata["requester_ip_address"],
            "user_agent": metadata["user_agent"],
            "model_id": payload["model_id"],
            "api_provider": payload["custom_llm_provider"],
        });
        let values = LabelValues::deserialize(values)
            .map_err(|error| CallbackError::Failed(format!("prometheus proxy_failure: {error}")))?;
        self.record_op(
            settings,
            &OpFacts::ProxyFailure(ProxyFailure {
                values,
                billed: None,
            }),
        )
    }

    fn record_op(&self, settings: &Settings, op: &OpFacts) -> Result<(), CallbackError> {
        ops::record(self.store(), settings, op).map_err(|error| {
            let name: &'static str = op.name().into();
            CallbackError::Failed(format!("prometheus {name}: {}", error.message))
        })
    }
}

/// The payload's `cache_hit` as `_increment_cache_metrics` reads it: `None` asks nothing of the
/// cache, `True` is a hit and anything else a miss.
fn cache_hit(payload: &Value) -> Option<bool> {
    match &payload["cache_hit"] {
        Value::Null => None,
        Value::Bool(true) => Some(true),
        _ => Some(false),
    }
}

/// `kwargs["model"]` once routed: the deployment's model without its provider, else the model the
/// payload logs.
fn routed_model(payload: &Value) -> &str {
    let logged = payload["model"].as_str().unwrap_or_default();
    payload["hidden_params"]["litellm_model_name"]
        .as_str()
        .map_or(logged, |model| {
            model.split_once('/').map_or(model, |(_, model)| model)
        })
}

/// Whether the proxy's router recognizes `name`, which a client-supplied model has to be for
/// the logger to label a series with it.
pub type Recognized = dyn Fn(&str) -> bool + Send + Sync;

/// `_bounded_requested_model_label`: a model the router recognizes, by a model group, an alias,
/// a routing group, a deployment id or a wildcard route, or a team's public name for a model, is
/// kept, and any other the client named is counted as `other`.
fn bounded(requested: &Value, is_recognized: &Recognized) -> Value {
    match requested {
        Value::Null => Value::Null,
        Value::String(name) if name.is_empty() || is_recognized(name) => requested.clone(),
        _ => Value::from(OVERFLOW_LABEL_VALUE),
    }
}

/// `_get_exception_class_name` of the exception the payload logs: the class, after its
/// provider's name capitalized. The proxy's own limiters' 429 keeps the `HTTPException` it was
/// labelled before, and a budget refusal names no provider.
fn exception_class(information: &Value) -> Value {
    let class = information["error_class"].as_str().unwrap_or_default();
    match class {
        "ProxyRateLimitError" => return Value::from("HTTPException"),
        "BudgetExceededError" => return Value::from(class),
        _ => {}
    }
    let provider = information["llm_provider"].as_str().unwrap_or_default();
    let mut letters = provider.chars();
    let prefix = letters.next().map_or_else(String::new, |first| {
        format!("{}{}.", first.to_uppercase(), letters.as_str())
    });
    Value::from(format!("{prefix}{class}"))
}

/// `value or ""`.
fn or_empty(value: &Value) -> Value {
    match json_truthy(value) {
        true => value.clone(),
        false => Value::from(""),
    }
}

/// The deployment labels the logging payload carries, and the logger's clock, which stands in for
/// an end time the call did not log.
fn host_facts(payload: &Value, settings: &Settings, now: Moment) -> HostFacts {
    let deployment_labels = ["model_group", "model_id", "api_base", "custom_llm_provider"]
        .into_iter()
        .map(|name| {
            (
                name.to_owned(),
                payload.get(name).cloned().unwrap_or(Value::Null),
            )
        })
        .collect();
    HostFacts {
        settings: settings.clone(),
        deployment_labels,
        now: Some(now),
    }
}

fn now() -> Moment {
    let elapsed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    Moment {
        us: i64::try_from(elapsed.as_micros()).unwrap_or(i64::MAX),
        is_aware: false,
    }
}

#[cfg(test)]
mod tests {
    use litellm_callbacks::{CallFacts, FieldValues, Hook};
    use rstest::rstest;

    use super::*;
    use crate::{
        LogLine, LogSink, ManualClock, SeriesLimits,
        exposition::{Scrape, render},
        families::default_store,
    };

    struct Quiet;

    impl LogSink for Quiet {
        fn log(&self, _line: &LogLine) {}
    }

    /// The logger as a host runs it, over every family Python's logger declares.
    struct Metrics {
        logger: Prometheus,
    }

    impl Metrics {
        fn attempt_ended(
            &self,
            input: &HookInput,
            is_recognized: &Recognized,
        ) -> Result<(), CallbackError> {
            self.logger.attempt_ended(input, &Settings::default())?;
            self.logger
                .deployment_failed(input, &Settings::default(), is_recognized)
        }

        fn post_call_failure(
            &self,
            input: &HookInput,
            is_recognized: &Recognized,
        ) -> Result<(), CallbackError> {
            self.logger
                .post_call_failure(input, &Settings::default(), is_recognized)
        }

        fn scrape(&self, names: Vec<String>) -> String {
            render(
                self.logger.store(),
                &Scrape {
                    names,
                    is_created_written: false,
                },
            )
        }
    }

    fn every_model() -> Box<Recognized> {
        Box::new(|_| true)
    }

    fn metrics() -> Metrics {
        let store = default_store(
            SeriesLimits::default(),
            Box::new(ManualClock::default()),
            None,
        )
        .unwrap_or_else(|error| panic!("{error}"));
        Metrics {
            logger: Prometheus::new(
                std::sync::Arc::new(store),
                std::sync::Arc::new(Quiet),
                false,
            ),
        }
    }

    /// The payload document of a call the master key made, as the gateway builds it.
    fn payload(status: &str) -> Value {
        json!({
            "model": "claude-haiku-5-5",
            "model_group": "claude",
            "model_id": "deployment-1",
            "api_base": "https://api.anthropic.com/v1/messages",
            "custom_llm_provider": "anthropic",
            "status": status,
            "stream": false,
            "prompt_tokens": 20,
            "completion_tokens": 10,
            "total_tokens": 30,
            "response_cost": 0.000_25,
            "request_tags": [],
            "response": {},
            "model_parameters": {},
            "metadata": {
                "user_api_key_hash": "litellm_proxy_master_key",
                "user_api_key_user_id": "default_user_id",
                "user_api_key_alias": null,
                "user_api_key_spend": null,
                "user_api_key_max_budget": null,
                "user_api_key_budget_reset_at": null,
                "user_api_key_user_email": null,
                "user_api_key_user_spend": null,
                "user_api_key_user_max_budget": null,
                "user_api_key_team_id": null,
                "user_api_key_team_alias": null,
                "user_api_key_team_spend": null,
                "user_api_key_team_max_budget": null,
                "user_api_key_org_id": null,
                "user_api_key_org_alias": null,
                "user_api_key_project_id": null,
                "user_api_key_project_alias": null,
                "user_api_key_end_user_id": null,
                "user_api_key_request_route": null,
                "requester_ip_address": "127.0.0.1",
                "user_agent": "curl/8",
            },
            "hidden_params": {"additional_headers": {}},
        })
    }

    fn ended(outcome: &str, values: Vec<(Field, Value)>) -> HookInput {
        let mut fields = FieldValues::new(attempt_reads());
        let status = if outcome == "success" {
            "success"
        } else {
            "failure"
        };
        for (field, value) in [
            vec![
                (Field::Outcome, json!(outcome)),
                (Field::StandardLoggingPayload, payload(status)),
                (Field::LoggedKeyIdentity, json!({"request_user": null})),
            ],
            values,
        ]
        .concat()
        {
            fields.insert(field, value);
        }
        HookInput {
            hook: Hook::AttemptEnded,
            fields,
            call: Some(CallFacts::default()),
        }
    }

    /// `ms` past a fixed second, naive as the logging payload's times are.
    fn moment(ms: u32) -> Value {
        json!({"year": 2026, "month": 11, "day": 23, "hour": 5, "minute": 0, "second": 0, "microsecond": ms * 1000})
    }

    fn sample<'a>(text: &'a str, name: &str) -> Vec<&'a str> {
        text.lines()
            .filter(|line| line.starts_with(&format!("{name}{{")))
            .collect()
    }

    #[rstest]
    #[case::a_miss(json!(false), 0, 1)]
    #[case::a_hit(json!(true), 1, 0)]
    #[case::the_cache_not_asked(Value::Null, 0, 0)]
    fn a_served_call_is_counted_by_the_cache_hit_its_logging_payload_logs(
        #[case] cache_hit: Value,
        #[case] hits: usize,
        #[case] misses: usize,
    ) {
        let metrics = metrics();
        let mut input = ended(
            "success",
            vec![
                (Field::Usage, json!({"response": {"prompt_tokens": 20}})),
                (Field::LoggedModelGroup, json!({"value": "claude"})),
                (
                    Field::Deployment,
                    json!({"model_info": {"id": "deployment-1"}, "provider": "anthropic"}),
                ),
            ],
        );
        let mut payload = payload("success");
        payload["cache_hit"] = cache_hit;
        input.fields.insert(Field::StandardLoggingPayload, payload);
        let ended = metrics.attempt_ended(&input, &*every_model());
        assert!(matches!(ended, Ok(())), "{ended:?}");
        let text = metrics.scrape(Vec::new());
        assert_eq!(
            (
                sample(&text, "litellm_cache_hits_metric_total").len(),
                sample(&text, "litellm_cache_misses_metric_total").len(),
            ),
            (hits, misses),
            "{text}"
        );
    }

    #[rstest]
    fn a_served_call_is_labelled_as_its_logging_payload_logs_it() {
        let metrics = metrics();
        let input = ended(
            "success",
            vec![
                (Field::Usage, json!({"response": {"prompt_tokens": 20}})),
                (Field::LoggedModelGroup, json!({"value": "claude"})),
                (
                    Field::Deployment,
                    json!({"model_info": {"id": "deployment-1"}, "provider": "anthropic"}),
                ),
                (
                    Field::AttemptTiming,
                    json!({
                        "start": moment(0),
                        "api_call_start": moment(100),
                        "end": moment(600),
                        "logged_start": moment(0),
                        "logged_end": moment(600),
                    }),
                ),
            ],
        );
        let ended = metrics.attempt_ended(&input, &*every_model());
        assert!(matches!(ended, Ok(())), "{ended:?}");
        let text = metrics.scrape(Vec::new());
        let deployment = sample(&text, "litellm_deployment_success_responses_total");
        assert_eq!(deployment.len(), 1, "{text}");
        for label in [
            "api_base=\"https://api.anthropic.com/v1/messages\"",
            "litellm_model_name=\"claude-haiku-5-5\"",
            "client_ip=\"127.0.0.1\"",
            "user_agent=\"curl/8\"",
        ] {
            assert!(deployment[0].contains(label), "{label} in {text}");
        }
        let spend = sample(&text, "litellm_spend_metric_total");
        assert!(spend[0].ends_with(" 0.00025"), "{text}");
        let tokens = sample(&text, "litellm_total_tokens_metric_total");
        assert!(tokens[0].ends_with(" 30.0"), "{text}");
    }

    #[rstest]
    fn a_failed_call_counts_a_failure() {
        let metrics = metrics();
        let _ = metrics.attempt_ended(&ended("failure", Vec::new()), &*every_model());
        let text = metrics.scrape(Vec::new());
        assert_eq!(
            sample(&text, "litellm_llm_api_failed_requests_metric_total").len(),
            1,
            "{text}"
        );
        assert!(sample(&text, "litellm_requests_metric_total").is_empty());
    }

    fn failed_payload(model_id: Value) -> Value {
        let mut payload = payload("failure");
        payload["model_id"] = model_id;
        payload["error_information"] = json!({
            "error_code": "500",
            "error_class": "InternalServerError",
            "llm_provider": "anthropic",
            "error_rate_limit_category": null,
            "error_rate_limit_type": null,
        });
        payload["metadata"]["user_api_key_request_route"] = json!("/v1/messages");
        payload
    }

    #[rstest]
    fn a_failed_call_counts_against_the_deployment_it_was_routed_to() {
        let metrics = metrics();
        let mut input = ended("failure", Vec::new());
        input.fields.insert(
            Field::StandardLoggingPayload,
            failed_payload(json!("deployment-1")),
        );
        let _ = metrics.attempt_ended(&input, &*every_model());
        let text = metrics.scrape(Vec::new());
        let failures = sample(&text, "litellm_deployment_failure_responses_total");
        assert_eq!(failures.len(), 1, "{text}");
        for label in [
            "exception_class=\"Anthropic.InternalServerError\"",
            "exception_status=\"500\"",
            "litellm_model_name=\"claude-haiku-5-5\"",
            "model_group=\"claude\"",
            "requested_model=\"claude\"",
            "model_id=\"deployment-1\"",
        ] {
            assert!(failures[0].contains(label), "{label} in {text}");
        }
        assert_eq!(
            sample(&text, "litellm_deployment_total_requests_total").len(),
            1,
            "{text}"
        );
        let state = sample(&text, "litellm_deployment_state");
        assert!(state[0].ends_with(" 1.0"), "{text}");
    }

    #[rstest]
    #[case::recognized(true, "requested_model=\"claude\"")]
    #[case::unrecognized(false, "requested_model=\"other\"")]
    fn a_call_refused_before_routing_is_counted_with_no_deployment(
        #[case] known: bool,
        #[case] requested: &str,
    ) {
        let metrics = metrics();
        let mut payload = failed_payload(Value::Null);
        payload["model"] = json!("claude");
        let mut input = ended("failure", Vec::new());
        input.fields.insert(Field::StandardLoggingPayload, payload);
        let is_recognized: Box<Recognized> = Box::new(move |_| known);
        let _ = metrics.attempt_ended(&input, &*is_recognized);
        let text = metrics.scrape(Vec::new());
        let failures = sample(&text, "litellm_deployment_failure_responses_total");
        assert!(failures[0].contains(requested), "{text}");
        assert!(failures[0].contains("model_id=\"\""), "{text}");
        assert!(
            sample(&text, "litellm_deployment_state").is_empty(),
            "{text}"
        );
    }

    #[rstest]
    #[case::answered(json!({"status_code": 529}), "529", "litellm_proxy_master_key")]
    #[case::refused_its_key(json!({"status_code": 401}), "401", "None")]
    #[case::never_answered(Value::Null, "500", "litellm_proxy_master_key")]
    fn a_failed_call_counts_as_the_proxy_answered_it(
        #[case] error: Value,
        #[case] status: &str,
        #[case] key: &str,
    ) {
        let metrics = metrics();
        let mut fields = FieldValues::new(failure_reads());
        fields.insert(
            Field::StandardLoggingPayload,
            failed_payload(json!("deployment-1")),
        );
        fields.insert(Field::Model, json!("claude"));
        if !error.is_null() {
            fields.insert(Field::Error, error);
        }
        let input = HookInput {
            hook: Hook::PostCallFailure,
            fields,
            call: Some(CallFacts::default()),
        };
        let ran = metrics.post_call_failure(&input, &*every_model());
        assert!(matches!(ran, Ok(())), "{ran:?}");
        let text = metrics.scrape(Vec::new());
        let failed = sample(&text, "litellm_proxy_failed_requests_metric_total");
        assert_eq!(failed.len(), 1, "{text}");
        for label in [
            format!("exception_status=\"{status}\""),
            format!("hashed_api_key=\"{key}\""),
            "route=\"/v1/messages\"".to_owned(),
            "client_ip=\"127.0.0.1\"".to_owned(),
            "user_agent=\"curl/8\"".to_owned(),
            "requested_model=\"claude\"".to_owned(),
            "exception_class=\"Anthropic.InternalServerError\"".to_owned(),
        ] {
            assert!(failed[0].contains(&label), "{label} in {text}");
        }
        let total = sample(&text, "litellm_proxy_total_requests_metric_total");
        assert!(
            total[0].contains(&format!("status_code=\"{status}\"")),
            "{text}"
        );
    }

    #[rstest]
    #[case::provider_raised(json!({"error_class": "RateLimitError", "llm_provider": "openai"}), "Openai.RateLimitError")]
    #[case::no_provider(json!({"error_class": "BadRequestError", "llm_provider": ""}), "BadRequestError")]
    #[case::proxy_limiter(json!({"error_class": "ProxyRateLimitError", "llm_provider": "litellm_proxy"}), "HTTPException")]
    #[case::budget(json!({"error_class": "BudgetExceededError", "llm_provider": "openai"}), "BudgetExceededError")]
    fn an_exception_is_named_as_the_logger_names_it(
        #[case] information: Value,
        #[case] expected: &str,
    ) {
        assert_eq!(exception_class(&information), json!(expected));
    }

    #[rstest]
    fn a_hook_without_a_payload_records_nothing() {
        let metrics = metrics();
        let mut input = ended("success", Vec::new());
        input.fields = FieldValues::new(attempt_reads());
        assert!(matches!(
            metrics.attempt_ended(&input, &*every_model()),
            Ok(())
        ));
        assert!(sample(&metrics.scrape(Vec::new()), "litellm_requests_metric_total").is_empty());
    }
}
