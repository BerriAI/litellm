//! `async_log_success_event` of Python's `PrometheusLogger`: what one successful attempt records,
//! in the order Python records it, cut into the steps [`crate::Step`] names. The failure step
//! reuses its zero-cost count and the key lookups here.

use std::cell::RefCell;

use litellm_callbacks::{
    CallbackError, GuardrailEntry, LoggedKeyIdentity, MetadataKind, Scalar, UsageRecord,
};
use serde_json::{Map, Value};

use crate::{
    attempt::{AttemptFacts, Moment, is_rejected, moment, py},
    emit::{
        Emitter, callback_error, not_comparable, not_subtractable, py_float, py_int,
        py_int_or_bool, py_positive_number,
    },
    labels::{LabelValues, Settings, tag_match_error},
    store::Op,
    wire::{
        is_py_number, is_truthy, or_empty, py_float_int, py_float_text, py_number, py_str,
        py_type_name,
    },
};

/// The success steps, as [`Success::run`] takes them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SuccessStep {
    Head,
    Limits,
    Latency,
    Tail,
}

/// The level `verbose_logger` writes a line at.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
pub enum Level {
    /// `verbose_logger.debug`.
    #[strum(serialize = "debug")]
    Debug,
    /// `verbose_logger.error`.
    #[strum(serialize = "error")]
    Error,
}

/// A line the logger writes, as `verbose_logger.<level>(format, *args)` with `%s` placeholders.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogLine {
    /// The level it is written at.
    pub level: Level,
    /// The `%`-format the line is written with.
    pub format: &'static str,
    /// The `str()` of each argument, in placeholder order.
    pub args: Vec<String>,
}

impl LogLine {
    /// A line at `level` of `format` with `args`.
    pub const fn new(level: Level, format: &'static str, args: Vec<String>) -> Self {
        Self {
            level,
            format,
            args,
        }
    }
}

/// `str(exception)` of the error a step stopped with, without its exception class.
pub fn exception_text(error: &CallbackError) -> String {
    let message = match error {
        CallbackError::Failed(message) => message.clone(),
        other => other.to_string(),
    };
    for prefix in ["KeyError: ", "TypeError: ", "ValueError: "] {
        if let Some(rest) = message.strip_prefix(prefix) {
            return rest.to_owned();
        }
    }
    message
}

/// `(end - start).total_seconds()`, `None` when either time is missing.
pub(crate) fn duration(
    start: Option<Moment>,
    end: Option<Moment>,
) -> Result<Option<f64>, CallbackError> {
    match (start, end) {
        (Some(start), Some(end)) if start.is_aware != end.is_aware => Err(callback_error(
            "TypeError: can't subtract offset-naive and offset-aware datetimes",
        )),
        #[allow(clippy::cast_precision_loss)]
        (Some(start), Some(end)) => Ok(Some((end.us - start.us) as f64 / 1_000_000.0)),
        _ => Ok(None),
    }
}

/// A stream's seconds per output token after its first chunk, `None` when that span is not measurable.
///
/// A first chunk stamped at the end is skipped, because success logging also stamps it there when
/// none was recorded.
fn decode_seconds_per_token(
    start: Option<Moment>,
    first: Option<Moment>,
    end: Option<Moment>,
    tokens: f64,
) -> Result<Option<f64>, CallbackError> {
    let waited = duration(start, first)?;
    let decoded = duration(first, end)?;
    Ok(match (waited, decoded) {
        (Some(waited), Some(decoded)) if tokens > 1.0 && waited >= 0.0 && decoded > 0.0 => {
            Some(decoded / (tokens - 1.0))
        }
        _ => None,
    })
}

/// `map[key]`, failing with `KeyError` when it is missing.
pub(crate) fn require_key<'a>(
    map: &'a Map<String, Value>,
    key: &str,
) -> Result<&'a Value, CallbackError> {
    map.get(key)
        .ok_or_else(|| callback_error(format!("KeyError: '{key}'")))
}

/// `map.get(key)`.
pub(crate) fn get<'a>(map: &'a Map<String, Value>, key: &str) -> &'a Value {
    map.get(key).unwrap_or(&Value::Null)
}

/// `standard_logging_payload["metadata"]`, failing as Python does when it is missing or no mapping.
pub(crate) fn metadata(facts: &AttemptFacts) -> Result<&LoggedKeyIdentity, CallbackError> {
    let identity = facts
        .identity
        .as_ref()
        .ok_or_else(|| callback_error("standard_logging_object is not a mapping"))?;
    match identity.metadata_kind {
        Some(MetadataKind::Mapping) => Ok(identity),
        Some(MetadataKind::Missing) => Err(callback_error("KeyError: 'metadata'")),
        _ => Err(callback_error("metadata is not subscriptable")),
    }
}

/// `metadata[key]` of a key the payload stamps, failing with `KeyError` when it was left out.
pub(crate) fn metadata_item(
    identity: &LoggedKeyIdentity,
    key: &str,
    value: Option<&Scalar>,
) -> Result<Value, CallbackError> {
    if identity
        .missing_keys
        .as_ref()
        .is_some_and(|missing| missing.iter().any(|name| name == key))
    {
        return Err(callback_error(format!("KeyError: '{key}'")));
    }
    Ok(py(value))
}

/// One successful attempt being recorded.
pub(crate) struct Success<'a> {
    /// Where the series are recorded.
    pub(crate) emit: Emitter<'a>,
    /// The attempt.
    pub(crate) facts: &'a AttemptFacts,
    /// The `input_sequence_length` label value, `None` when the label is not emitted.
    pub(crate) input_sequence_length: Value,
    /// The lines the steps log.
    pub(crate) logs: &'a RefCell<Vec<LogLine>>,
}

impl Success<'_> {
    fn settings(&self) -> &Settings {
        self.facts.settings()
    }

    /// Records `step`, stopping where Python raises.
    pub(crate) fn run(&self, step: SuccessStep) -> Result<(), CallbackError> {
        let facts = self.facts;
        let identity = metadata(facts)?;
        let labels = &facts.deployment_labels;
        let user_id = metadata_item(identity, "user_api_key_user_id", identity.user_id.as_ref())?;
        let hashed_api_key =
            metadata_item(identity, "user_api_key_hash", identity.key_hash.as_ref())?;
        let api_key_alias =
            metadata_item(identity, "user_api_key_alias", identity.key_alias.as_ref())?;
        let team = metadata_item(identity, "user_api_key_team_id", identity.team_id.as_ref())?;
        let team_alias = metadata_item(
            identity,
            "user_api_key_team_alias",
            identity.team_alias.as_ref(),
        )?;
        let response_cost = py(facts.cost.response_cost.as_ref());
        let tags = facts.tag_values()?;
        let model_group = require_key(labels, "model_group")?;
        let user_email = metadata_item(
            identity,
            "user_api_key_user_email",
            identity.user_email.as_ref(),
        )?;
        let model_id = require_key(labels, "model_id")?;
        let api_base = require_key(labels, "api_base")?;
        let api_provider = require_key(labels, "custom_llm_provider")?;
        let model = &facts.model;
        let stream = if self.settings().emit_stream_label {
            Value::from(py_str(&py(facts.request.stream.as_ref())))
        } else {
            Value::Null
        };
        let values = LabelValues {
            tags,
            custom_metadata_labels: facts.custom_metadata_labels(),
            ..LabelValues::default()
        }
        .with("end_user", facts.end_user_id())
        .with("hashed_api_key", hashed_api_key)
        .with("api_key_alias", api_key_alias)
        .with("requested_model", model_group.clone())
        .with("model_group", model_group.clone())
        .with("team", team)
        .with("team_alias", team_alias)
        .with("project_id", py(identity.project_id.as_ref()))
        .with("project_alias", py(identity.project_alias.as_ref()))
        .with("org_id", py(identity.org_id.as_ref()))
        .with("org_alias", py(identity.org_alias.as_ref()))
        .with("user", user_id)
        .with("user_email", user_email)
        .with("status_code", Value::from("200"))
        .with("model", model.clone())
        .with("litellm_model_name", model.clone())
        .with("model_id", model_id.clone())
        .with("api_base", api_base.clone())
        .with("api_provider", api_provider.clone())
        .with("route", py(identity.request_route.as_ref()))
        .with("client_ip", py(facts.request.client_ip.as_ref()))
        .with("user_agent", py(facts.request.user_agent.as_ref()))
        .with("stream", stream)
        .with(
            "service_tier",
            facts
                .request
                .service_tier
                .clone()
                .map_or(Value::Null, Value::from),
        );
        match step {
            SuccessStep::Head => {
                let context = values
                    .checked_context(self.settings())
                    .map_err(callback_error)?;
                self.emit.inc("litellm_requests_metric", &context, 1.0)?;
                self.emit
                    .inc("litellm_spend_metric", &context, py_float(&response_cost)?)?;
                self.zero_cost(&values)?;
                self.tokens(&values)
            }
            SuccessStep::Limits => {
                self.virtual_key(&values)?;
                self.rate_limits(&values)
            }
            SuccessStep::Latency => {
                self.latency(&values)?;
                if let Err(error) = self.deployment(&values) {
                    self.log(LogLine::new(
                        Level::Error,
                        "Prometheus Error: set_llm_deployment_success_metrics. Exception occured - %s",
                        vec![exception_text(&error)],
                    ));
                }
                Ok(())
            }
            SuccessStep::Tail => {
                self.cache(&values)?;
                self.media(&values)?;
                self.mcp(&values, &response_cost)?;
                self.proxy_total(model_group, &values)
            }
        }
    }

    /// Counts a request whose cost is zero, by the reason the payload gives.
    pub(crate) fn zero_cost(&self, values: &LabelValues) -> Result<(), CallbackError> {
        let cost = &self.facts.cost;
        let diagnostic = cost.zero_cost.as_ref();
        if diagnostic.is_none() && !is_rejected(cost.rejected.as_ref(), "zero_cost") {
            return Ok(());
        }
        let name = "litellm_zero_cost_requests_total";
        let mut labels = self.emit.labels(name, &values.context(self.settings()));
        if labels.names.iter().any(|label| label == "reason") {
            let reason = diagnostic
                .filter(|diagnostic| diagnostic.reason_present == Some(true))
                .ok_or_else(|| callback_error("KeyError: 'reason'"))?;
            labels.set("reason", Some(py_str(&py(reason.reason.as_ref()))));
        }
        self.emit.record(name, &labels, Op::Inc(1.0), false)
    }

    fn tokens(&self, values: &LabelValues) -> Result<(), CallbackError> {
        let usage = &self.facts.usage;
        let context = values.context(self.settings());
        for (name, value) in [
            (
                "litellm_total_tokens_metric",
                py(usage.total_tokens.as_ref()),
            ),
            (
                "litellm_input_tokens_metric",
                py(usage.prompt_tokens.as_ref()),
            ),
            (
                "litellm_output_tokens_metric",
                self.facts.completion_tokens(),
            ),
        ] {
            self.emit.inc(name, &context, py_float(&value)?)?;
        }
        let (cached, cache_write) = if self.facts.is_cache_hit == Some(true) {
            (Value::Null, Value::Null)
        } else {
            (
                py(usage.cached_tokens.as_ref()),
                cache_write_tokens(usage).map_or(Value::Null, Value::from),
            )
        };
        let sparse = [
            ("litellm_input_cached_tokens_metric", cached),
            ("litellm_input_cache_creation_tokens_metric", cache_write),
            (
                "litellm_input_audio_tokens_metric",
                py(usage.prompt_audio_tokens.as_ref()),
            ),
            (
                "litellm_output_reasoning_tokens_metric",
                py(usage.reasoning_tokens.as_ref()),
            ),
            (
                "litellm_output_audio_tokens_metric",
                py(usage.completion_audio_tokens.as_ref()),
            ),
        ];
        self.sparse(&sparse, &context)
    }

    fn sparse(
        &self,
        counters: &[(&str, Value)],
        context: &crate::labels::LabelContext,
    ) -> Result<(), CallbackError> {
        for (name, value) in counters {
            if let Some(amount) = py_positive_number(value) {
                self.emit.inc(name, context, amount)?;
            }
        }
        Ok(())
    }

    fn rate_limits(&self, values: &LabelValues) -> Result<(), CallbackError> {
        const DESCRIPTORS: [(&str, &str, &str, &str, &str); 12] = [
            (
                "api_key",
                "requests",
                "requests",
                "litellm_api_key_rate_limit_allowed_metric",
                "litellm_api_key_rate_limit_used_metric",
            ),
            (
                "api_key",
                "tokens",
                "tokens",
                "litellm_api_key_rate_limit_allowed_metric",
                "litellm_api_key_rate_limit_used_metric",
            ),
            (
                "team",
                "requests",
                "requests",
                "litellm_team_rate_limit_allowed_metric",
                "litellm_team_rate_limit_used_metric",
            ),
            (
                "team",
                "tokens",
                "tokens",
                "litellm_team_rate_limit_allowed_metric",
                "litellm_team_rate_limit_used_metric",
            ),
            (
                "model_per_team",
                "requests",
                "requests",
                "litellm_team_model_rate_limit_allowed_metric",
                "litellm_team_model_rate_limit_used_metric",
            ),
            (
                "model_per_team",
                "tokens",
                "tokens",
                "litellm_team_model_rate_limit_allowed_metric",
                "litellm_team_model_rate_limit_used_metric",
            ),
            (
                "model_per_team_itpm",
                "tokens",
                "input_tokens",
                "litellm_team_model_rate_limit_allowed_metric",
                "litellm_team_model_rate_limit_used_metric",
            ),
            (
                "model_per_team_otpm",
                "tokens",
                "output_tokens",
                "litellm_team_model_rate_limit_allowed_metric",
                "litellm_team_model_rate_limit_used_metric",
            ),
            (
                "model_per_project",
                "requests",
                "requests",
                "litellm_project_model_rate_limit_allowed_metric",
                "litellm_project_model_rate_limit_used_metric",
            ),
            (
                "model_per_project",
                "tokens",
                "tokens",
                "litellm_project_model_rate_limit_allowed_metric",
                "litellm_project_model_rate_limit_used_metric",
            ),
            (
                "model_per_project_itpm",
                "tokens",
                "input_tokens",
                "litellm_project_model_rate_limit_allowed_metric",
                "litellm_project_model_rate_limit_used_metric",
            ),
            (
                "model_per_project_otpm",
                "tokens",
                "output_tokens",
                "litellm_project_model_rate_limit_allowed_metric",
                "litellm_project_model_rate_limit_used_metric",
            ),
        ];
        let header = |name: String| -> Option<i128> {
            self.facts
                .limiter_header(&name)
                .and_then(|value| py_int(&py(Some(value))))
        };
        for (descriptor, header_type, rate_limit_type, allowed, used) in DESCRIPTORS {
            let limit = header(format!("x-ratelimit-{descriptor}-limit-{header_type}"));
            let remaining = header(format!("x-ratelimit-{descriptor}-remaining-{header_type}"));
            let context = values
                .clone()
                .with("rate_limit_type", Value::from(rate_limit_type))
                .checked_context(self.settings())
                .map_err(callback_error)?;
            let labels = self.emit.labels(allowed, &context);
            let (Some(limit), Some(remaining)) = (limit, remaining) else {
                self.emit.remove(allowed, &labels);
                self.emit.remove(used, &labels);
                continue;
            };
            #[allow(clippy::cast_precision_loss)]
            let (limit_value, used_value) = (limit as f64, (limit - remaining) as f64);
            self.emit
                .record(allowed, &labels, Op::Set(limit_value), false)?;
            self.emit
                .record(used, &labels, Op::Set(used_value), false)?;
        }
        Ok(())
    }

    fn check_tag_match(&self, values: &LabelValues) -> Result<(), CallbackError> {
        tag_match_error(&values.tags, &self.settings().custom_tags)
            .map_or(Ok(()), |error| Err(callback_error(error)))
    }

    /// Writes `line` to the step's log.
    pub(crate) fn log(&self, line: LogLine) {
        self.logs.borrow_mut().push(line);
    }

    fn times(&self) -> [Option<Moment>; 4] {
        let timing = &self.facts.timing;
        [
            moment(timing.start.as_ref()),
            moment(timing.end.as_ref()),
            moment(timing.api_call_start.as_ref()),
            moment(timing.completion_start.as_ref()),
        ]
    }

    fn latency(&self, values: &LabelValues) -> Result<(), CallbackError> {
        let [_, _, api_call_start_time, completion_start_time] = self.times();
        let (start_time, end_time) = self.facts.latency_window();
        let sequenced = if self.input_sequence_length.is_null() {
            values.clone()
        } else {
            values
                .clone()
                .with("input_sequence_length", self.input_sequence_length.clone())
        };
        let context = sequenced.context(self.settings());
        let plain = values.context(self.settings());
        let ttft = duration(api_call_start_time, completion_start_time)?;
        if let Some(ttft) = ttft
            && self.facts.is_stream
        {
            self.check_tag_match(values)?;
            self.emit
                .observe("litellm_llm_api_time_to_first_token_metric", &context, ttft)?;
        }
        if let Some(total) = duration(api_call_start_time, end_time)? {
            self.check_tag_match(values)?;
            self.emit
                .observe("litellm_llm_api_latency_metric", &context, total)?;
        }
        let queue = py(self.facts.timing.queue_seconds.as_ref());
        let queue_seconds = if queue.is_null() {
            None
        } else {
            Some(py_number(&queue).ok_or_else(|| not_comparable(">=", &queue))?)
        }
        .filter(|seconds| *seconds >= 0.0);
        if let Some(total) = duration(start_time, end_time)? {
            let observed = queue_seconds.map_or(total, |queue| total + queue);
            self.check_tag_match(values)?;
            self.emit
                .observe("litellm_request_total_latency_metric", &context, observed)?;
        }
        if let Some(queue) = queue_seconds {
            self.check_tag_match(values)?;
            self.emit
                .observe("litellm_request_queue_time_seconds", &plain, queue)?;
        }
        Ok(())
    }

    fn cache(&self, values: &LabelValues) -> Result<(), CallbackError> {
        let context = values.context(self.settings());
        let usage = &self.facts.usage;
        match self.facts.is_cache_hit {
            None => {}
            Some(true) => {
                self.check_tag_match(values)?;
                self.emit.inc("litellm_cache_hits_metric", &context, 1.0)?;
                let total = py(usage.total_tokens.as_ref());
                let total = py_number(&total)
                    .or_else(|| total.as_bool().map(|flag| if flag { 1.0 } else { 0.0 }))
                    .ok_or_else(|| not_comparable(">", &total))?;
                if total > 0.0 {
                    self.emit
                        .inc("litellm_cached_tokens_metric", &context, total)?;
                }
                return Ok(());
            }
            Some(false) => {
                self.check_tag_match(values)?;
                self.emit
                    .inc("litellm_cache_misses_metric", &context, 1.0)?;
            }
        }
        let (read, creation) = provider_cache_tokens(usage);
        if read > 0.0 {
            self.check_tag_match(values)?;
            self.emit.inc(
                "litellm_provider_cache_read_input_tokens_metric",
                &context,
                read,
            )?;
        }
        if creation > 0.0 {
            self.check_tag_match(values)?;
            self.emit.inc(
                "litellm_provider_cache_creation_input_tokens_metric",
                &context,
                creation,
            )?;
        }
        Ok(())
    }

    fn media(&self, values: &LabelValues) -> Result<(), CallbackError> {
        let usage = &self.facts.usage;
        let context = values.context(self.settings());
        let counters = [
            (
                "litellm_video_duration_seconds_metric",
                py(usage.duration_seconds.as_ref()),
            ),
            (
                "litellm_images_generated_metric",
                py(usage.output_image_count.as_ref()),
            ),
        ];
        for (name, value) in &counters {
            if let Some(amount) = py_positive_number(value) {
                self.check_tag_match(values)?;
                self.emit.inc(name, &context, amount)?;
            }
        }
        Ok(())
    }

    fn mcp(&self, values: &LabelValues, response_cost: &Value) -> Result<(), CallbackError> {
        let Some(tool) = &self.facts.mcp else {
            return Ok(());
        };
        let mcp = LabelValues::default()
            .with("mcp_tool_name", py(tool.name.as_ref()))
            .with("mcp_server_name", py(tool.server_name.as_ref()))
            .with("hashed_api_key", values.get("hashed_api_key").clone())
            .with("api_key_alias", values.get("api_key_alias").clone())
            .with("team", values.get("team").clone())
            .with("team_alias", values.get("team_alias").clone())
            .with("user", values.get("user").clone())
            .with("end_user", values.get("end_user").clone());
        let context = mcp.context(self.settings());
        self.emit
            .inc("litellm_mcp_tool_calls_total", &context, 1.0)?;
        let cost = py_number(response_cost)
            .or_else(|| response_cost.as_bool().map(f64::from))
            .ok_or_else(|| not_comparable(">", response_cost))?;
        if cost > 0.0 {
            self.emit
                .inc("litellm_mcp_tool_call_spend_metric", &context, cost)?;
        }
        Ok(())
    }

    fn virtual_key(&self, values: &LabelValues) -> Result<(), CallbackError> {
        let Some(key) = self.facts.key()? else {
            return Ok(());
        };
        let remaining = |given: &Value, kind: &str| -> Value {
            if !given.is_null() {
                return given.clone();
            }
            self.v3_header(&format!("x-ratelimit-model_per_key-remaining-{kind}"))
                .map_or_else(|| Value::from(i64::MAX), Value::from)
        };
        let requests = remaining(&key.remaining_requests, "requests");
        let tokens = remaining(&key.remaining_tokens, "tokens");
        let key_values = LabelValues {
            custom_metadata_labels: self.facts.custom_metadata_labels(),
            ..LabelValues::default()
        }
        .with("hashed_api_key", key.hashed)
        .with("api_key_alias", values.get("api_key_alias").clone())
        .with("model", key.model_group)
        .with("model_id", values.get("model_id").clone());
        let context = key_values.context(self.settings());
        for (name, value) in [
            ("litellm_remaining_api_key_requests_for_model", requests),
            ("litellm_remaining_api_key_tokens_for_model", tokens),
        ] {
            let labels = self.emit.labels(name, &context);
            self.emit
                .record_with(name, &labels, || py_float(&value).map(Op::Set), false)?;
        }
        Ok(())
    }

    fn v3_header(&self, name: &str) -> Option<i64> {
        match self.facts.limiter_header(name) {
            Some(Scalar::Int(number)) => i64::try_from(*number).ok(),
            _ => None,
        }
    }

    fn model_info(&self, key: &str) -> Result<Value, CallbackError> {
        let deployment = &self.facts.deployment;
        match &deployment.model_info {
            Some(info) => Ok(py(match key {
                "id" => info.id.as_ref(),
                "tpm" => info.tpm.as_ref(),
                _ => info.rpm.as_ref(),
            })),
            None if is_rejected(deployment.rejected.as_ref(), "model_info") => {
                Err(callback_error("'model_info' has no attribute 'get'"))
            }
            None => Ok(Value::Null),
        }
    }

    fn deployment(&self, values: &LabelValues) -> Result<(), CallbackError> {
        let facts = self.facts;
        let deployment = &facts.deployment;
        let api_base = require_key(&facts.deployment_labels, "api_base")?;
        let model = &facts.model;
        let provider = py(deployment.provider.as_ref());
        let model_id = self.model_info("id")?;
        let info_truthy = deployment.model_info.is_some()
            || is_rejected(deployment.rejected.as_ref(), "model_info");
        if info_truthy || deployment.params_present == Some(true) {
            let deployment_values = LabelValues::default()
                .with("litellm_model_name", model.clone())
                .with("model_id", model_id.clone())
                .with("api_base", api_base.clone())
                .with("api_provider", provider.clone())
                .with("model_group", values.get("model_group").clone());
            let context = deployment_values.context(self.settings());
            for (name, key, fallback) in [
                (
                    "litellm_deployment_tpm_limit",
                    "tpm",
                    py(deployment.tpm.as_ref()),
                ),
                (
                    "litellm_deployment_rpm_limit",
                    "rpm",
                    py(deployment.rpm.as_ref()),
                ),
            ] {
                let own = self.model_info(key)?;
                let limit = if is_truthy(&own) { own } else { fallback };
                if limit.is_null() {
                    continue;
                }
                let labels = self.emit.labels(name, &context);
                self.emit
                    .record_with(name, &labels, || py_float(&limit).map(Op::Set), false)?;
            }
        }
        let state = &facts.rate_limits;
        if state.hidden_params_present != Some(true) {
            return Err(callback_error("hidden_params is not subscriptable"));
        }
        let remaining_requests = gauge_reading(&py(state.provider_remaining_requests.as_ref()));
        let remaining_tokens = gauge_reading(&py(state.provider_remaining_tokens.as_ref()));
        let context = values.context(self.settings());
        let overhead = py(facts.timing.overhead_ms.as_ref());
        if is_truthy(&overhead) {
            let name = "litellm_overhead_latency_metric";
            let labels = self.emit.labels(name, &context);
            self.emit.record_with(
                name,
                &labels,
                || py_divide(&overhead, 1000.0).map(Op::Observe),
                false,
            )?;
        }
        let guardrail = guardrail_overhead_seconds(facts.guardrails.as_deref())?;
        if !overhead.is_null() || guardrail > 0.0 {
            let base = if is_truthy(&overhead) {
                py_divide(&overhead, 1000.0)?
            } else {
                0.0
            };
            let name = "litellm_overhead_with_guardrails_latency_metric";
            let labels = self.emit.labels(name, &context);
            self.emit
                .record(name, &labels, Op::Observe(base + guardrail), false)?;
        }
        for (name, reading) in [
            ("litellm_remaining_requests_metric", remaining_requests),
            ("litellm_remaining_tokens_metric", remaining_tokens),
        ] {
            if let Some(reading) = reading {
                let labels = self.emit.labels(name, &context);
                self.emit.record(name, &labels, Op::Set(reading), false)?;
            }
        }
        set_deployment_state(
            &self.emit,
            0.0,
            &or_empty(model),
            &or_empty(&model_id),
            &or_empty(api_base),
            &or_empty(&provider),
        )?;
        self.emit
            .inc("litellm_deployment_success_responses", &context, 1.0)?;
        self.emit
            .inc("litellm_deployment_total_requests", &context, 1.0)?;
        let [start_time, end_time, _, completion_start_time] = self.times();
        let response = duration(start_time, end_time)?
            .ok_or_else(|| not_subtractable(end_time.is_some(), start_time.is_some()))?;
        let output_tokens = facts.completion_tokens();
        if output_tokens.is_null() {
            return Ok(());
        }
        let tokens = py_number(&output_tokens)
            .or_else(|| {
                output_tokens
                    .as_bool()
                    .map(|flag| if flag { 1.0 } else { 0.0 })
            })
            .ok_or_else(|| not_comparable(">", &output_tokens))?;
        let first =
            completion_start_time.filter(|_| facts.timing.completion_start_present != Some(false));
        let per_token = if facts.is_stream {
            decode_seconds_per_token(start_time, first, end_time, tokens)?
        } else {
            (tokens > 0.0).then(|| response / tokens)
        };
        if let Some(per_token) = per_token {
            let name = "litellm_deployment_latency_per_output_token";
            let labels = self.emit.labels(name, &context);
            self.emit
                .record(name, &labels, Op::Observe(per_token), false)?;
        }
        Ok(())
    }

    fn proxy_total(&self, model_group: &Value, values: &LabelValues) -> Result<(), CallbackError> {
        let requested = match &self.facts.deployment.original_model_group {
            Some(text) if !text.is_empty() => Value::from(text.clone()),
            _ => model_group.clone(),
        };
        let context = values
            .clone()
            .with("requested_model", requested)
            .checked_context(self.settings())
            .map_err(callback_error)?;
        self.emit
            .inc("litellm_proxy_total_requests_metric", &context, 1.0)
    }
}

/// `set_litellm_deployment_state`: the deployment's state gauge set to `state`.
fn set_deployment_state(
    emit: &Emitter<'_>,
    state: f64,
    litellm_model_name: &Value,
    model_id: &Value,
    api_base: &Value,
    api_provider: &Value,
) -> Result<(), CallbackError> {
    let values = LabelValues::default()
        .with("litellm_model_name", litellm_model_name.clone())
        .with("model_id", model_id.clone())
        .with("api_base", api_base.clone())
        .with("api_provider", api_provider.clone());
    let name = "litellm_deployment_state";
    let labels = emit.labels(name, &values.context(emit.settings));
    emit.record(name, &labels, Op::Set(state), false)
}

fn gauge_reading(value: &Value) -> Option<f64> {
    match value {
        _ if is_py_number(value) => py_float_int(value),
        Value::Bool(flag) => Some(if *flag { 1.0 } else { 0.0 }),
        Value::String(text) => py_float_text(text),
        _ => None,
    }
}

fn py_divide(value: &Value, by: f64) -> Result<f64, CallbackError> {
    match value {
        _ if is_py_number(value) => py_number(value).map(|number| number / by),
        Value::Bool(flag) => Some(if *flag { 1.0 } else { 0.0 } / by),
        _ => None,
    }
    .ok_or_else(|| {
        callback_error(format!(
            "unsupported operand type(s) for /: '{}' and 'int'",
            py_type_name(value)
        ))
    })
}

fn guardrail_overhead_seconds(entries: Option<&[GuardrailEntry]>) -> Result<f64, CallbackError> {
    let mut total = 0.0;
    for entry in entries.unwrap_or_default() {
        if entry.mapping != Some(true) {
            return Err(callback_error("guardrail info has no attribute 'get'"));
        }
        let names: Vec<&str> = entry
            .modes
            .iter()
            .flatten()
            .filter_map(|mode| match mode {
                Some(Scalar::Text(name)) => Some(name.as_str()),
                _ => None,
            })
            .collect();
        let additive = !names.is_empty()
            && names
                .iter()
                .all(|name| matches!(*name, "pre_call" | "post_call"));
        if !additive {
            continue;
        }
        let duration = py(entry.duration.as_ref());
        if is_truthy(&duration) {
            total += py_float(&duration)?;
        }
    }
    Ok(total)
}

fn cache_write_tokens(usage: &UsageRecord) -> Option<i64> {
    [&usage.cache_write_tokens, &usage.cache_creation_tokens]
        .into_iter()
        .find_map(|value| match value {
            Some(Scalar::Int(number)) => i64::try_from(*number).ok(),
            _ => None,
        })
}

fn provider_cache_tokens(usage: &UsageRecord) -> (f64, f64) {
    let read_raw = py(usage.cache_read_input_tokens.as_ref());
    let write_raw = py(usage.cache_creation_input_tokens.as_ref());
    let mut read = py_int_or_bool(&read_raw).unwrap_or(0.0);
    let mut creation = py_int_or_bool(&write_raw).unwrap_or(0.0);
    if read_raw.is_null()
        && let Some(cached) = py_int_or_bool(&py(usage.cached_tokens.as_ref()))
    {
        read = cached;
    }
    if write_raw.is_null()
        && let Some(write) = cache_write_tokens(usage)
    {
        #[allow(clippy::cast_precision_loss)]
        {
            creation = write as f64;
        }
    }
    (read, creation)
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use litellm_callbacks::Moment as Stamp;

    use super::*;
    use crate::{FamilySpec, GaugeMode, Kind, ManualClock, SeriesLimits, Step, Store, record};

    const PER_TOKEN: &str = "litellm_deployment_latency_per_output_token";
    const SUCCEEDED: &str = "litellm_deployment_success_responses";

    fn at(second: u8) -> Option<Stamp> {
        Some(Stamp {
            year: 2026,
            month: 1,
            day: 1,
            second,
            ..Stamp::default()
        })
    }

    fn store() -> Store {
        let store = Store::new(SeriesLimits::default(), Box::new(ManualClock::default()));
        for (name, kind) in [(PER_TOKEN, Kind::Histogram), (SUCCEEDED, Kind::Counter)] {
            store
                .register(FamilySpec {
                    declared: name.to_owned(),
                    documentation: "doc".to_owned(),
                    kind,
                    labelnames: vec!["model_group".to_owned()],
                    excluded: Vec::new(),
                    buckets: vec![1.0],
                    mode: GaugeMode::All,
                    is_wrapped: false,
                    is_overflow_shared: true,
                })
                .unwrap_or_else(|error| panic!("{error}"));
        }
        store
    }

    fn attempt(is_stream: bool, first: Option<Stamp>, completion_tokens: u64) -> AttemptFacts {
        let decoded = |value: Value| -> Map<String, Value> {
            serde_json::from_value(value).unwrap_or_else(|error| panic!("{error}"))
        };
        let mut facts = AttemptFacts {
            is_stream,
            identity: serde_json::from_value(json!({"metadata_kind": "mapping"})).ok(),
            deployment_labels: decoded(json!({
                "model_group": "group",
                "model_id": "id",
                "api_base": "base",
                "custom_llm_provider": "openai",
            })),
            tags: Some(Vec::new()),
            ..AttemptFacts::default()
        };
        facts.usage.completion_tokens = serde_json::from_value(json!(completion_tokens)).ok();
        facts.rate_limits.hidden_params_present = Some(true);
        facts.timing.start = at(10);
        facts.timing.end = at(20);
        facts.timing.completion_start = first;
        facts.timing.completion_start_present = Some(first.is_some());
        facts
    }

    fn observed(store: &Store, name: &str) -> Vec<(f64, f64)> {
        let id = store
            .family(name)
            .unwrap_or_else(|| panic!("{name} is registered"));
        store
            .snapshot(id)
            .series
            .into_iter()
            .map(|(_, series)| (series.value, series.sum))
            .collect()
    }

    const PROMPT_CACHE_COUNTERS: [&str; 6] = [
        "litellm_provider_cache_read_input_tokens_metric",
        "litellm_provider_cache_creation_input_tokens_metric",
        "litellm_input_cached_tokens_metric",
        "litellm_input_cache_creation_tokens_metric",
        "litellm_cache_hits_metric",
        "litellm_cached_tokens_metric",
    ];

    #[rstest]
    #[case::provider_request(Some(false), vec![vec![25.0], vec![10.0], vec![25.0], vec![10.0], vec![], vec![]])]
    #[case::response_cache_hit(Some(true), vec![vec![], vec![], vec![], vec![], vec![1.0], vec![100.0]])]
    fn only_a_provider_request_counts_provider_prompt_cache_tokens(
        #[case] is_cache_hit: Option<bool>,
        #[case] counted: Vec<Vec<f64>>,
    ) {
        let store = Store::new(SeriesLimits::default(), Box::new(ManualClock::default()));
        for name in PROMPT_CACHE_COUNTERS {
            store
                .register(FamilySpec {
                    declared: name.to_owned(),
                    documentation: "doc".to_owned(),
                    kind: Kind::Counter,
                    labelnames: vec!["model_group".to_owned()],
                    excluded: Vec::new(),
                    buckets: Vec::new(),
                    mode: GaugeMode::All,
                    is_wrapped: false,
                    is_overflow_shared: true,
                })
                .unwrap_or_else(|error| panic!("{error}"));
        }
        let mut facts = attempt(false, None, 20);
        facts.is_cache_hit = is_cache_hit;
        facts.usage = serde_json::from_value(json!({
            "prompt_tokens": 80,
            "completion_tokens": 20,
            "total_tokens": 100,
            "cached_tokens": 25,
            "cache_creation_tokens": 10,
        }))
        .unwrap_or_else(|error| panic!("{error}"));
        facts.cost = serde_json::from_value(json!({"response_cost": 0.5}))
            .unwrap_or_else(|error| panic!("{error}"));

        let head = record(&store, &facts, Step::SuccessHead, None);
        let tail = record(&store, &facts, Step::SuccessTail, None);

        assert_eq!(head.outcome.map_err(|error| format!("{error:?}")), Ok(()));
        assert_eq!(tail.outcome.map_err(|error| format!("{error:?}")), Ok(()));
        assert_eq!(
            PROMPT_CACHE_COUNTERS
                .into_iter()
                .map(|name| observed(&store, name)
                    .into_iter()
                    .map(|(count, _)| count)
                    .collect::<Vec<_>>())
                .collect::<Vec<_>>(),
            counted
        );
    }

    #[rstest]
    #[case::stream_decodes_after_the_first_chunk(true, at(12), 5, vec![2.0])]
    #[case::stream_whose_first_chunk_is_its_start(true, at(10), 5, vec![2.5])]
    #[case::stream_of_two_tokens(true, at(12), 2, vec![8.0])]
    #[case::stream_of_one_token(true, at(12), 1, vec![])]
    #[case::stream_without_a_first_chunk(true, None, 5, vec![])]
    #[case::stream_whose_first_chunk_is_its_end(true, at(20), 5, vec![])]
    #[case::stream_whose_first_chunk_precedes_it(true, at(9), 5, vec![])]
    #[case::stream_whose_first_chunk_follows_it(true, at(21), 5, vec![])]
    #[case::whole_response_of_five_tokens(false, None, 5, vec![2.0])]
    #[case::whole_response_of_one_token(false, None, 1, vec![10.0])]
    #[case::whole_response_of_no_tokens(false, None, 0, vec![])]
    #[case::whole_response_ignores_a_first_chunk(false, at(12), 5, vec![2.0])]
    fn a_success_observes_its_seconds_per_output_token(
        #[case] is_stream: bool,
        #[case] first: Option<Stamp>,
        #[case] completion_tokens: u64,
        #[case] seconds_per_token: Vec<f64>,
    ) {
        let store = store();
        let recorded = record(
            &store,
            &attempt(is_stream, first, completion_tokens),
            Step::SuccessLatency,
            None,
        );
        assert_eq!(
            recorded.outcome.map_err(|error| format!("{error:?}")),
            Ok(())
        );
        assert_eq!(
            observed(&store, PER_TOKEN)
                .into_iter()
                .map(|(_, sum)| sum)
                .collect::<Vec<_>>(),
            seconds_per_token
        );
        assert_eq!(
            observed(&store, SUCCEEDED)
                .into_iter()
                .map(|(count, _)| count)
                .collect::<Vec<_>>(),
            vec![1.0]
        );
    }

    #[rstest]
    #[case::unflagged_first_chunk_is_measured(None, at(12), vec![2.0])]
    #[case::unflagged_first_chunk_at_its_end(None, at(20), vec![])]
    #[case::first_chunk_flagged_absent(Some(false), at(12), vec![])]
    fn a_stream_measures_a_first_chunk_unless_it_is_flagged_absent(
        #[case] is_first_present: Option<bool>,
        #[case] first: Option<Stamp>,
        #[case] seconds_per_token: Vec<f64>,
    ) {
        let store = store();
        let mut facts = attempt(true, first, 5);
        facts.timing.completion_start_present = is_first_present;
        let recorded = record(&store, &facts, Step::SuccessLatency, None);
        assert_eq!(
            recorded.outcome.map_err(|error| format!("{error:?}")),
            Ok(())
        );
        assert_eq!(
            observed(&store, PER_TOKEN)
                .into_iter()
                .map(|(_, sum)| sum)
                .collect::<Vec<_>>(),
            seconds_per_token
        );
    }
}
