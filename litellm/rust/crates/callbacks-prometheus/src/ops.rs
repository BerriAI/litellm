//! The metrics the proxy records outside an attempt's success and failure logs: deployment
//! health, guardrails, managed files and batches, budgets, limiter shares and the proxy's own
//! failures. Each op is one `PrometheusLogger` method, which [`record`] runs over the op's
//! [`OpFacts`]. [`apply`] reads an op by name and its facts as JSON, for fixtures and the Python
//! bridge.

use serde::{Deserialize, Deserializer};
use serde_json::Value;

use crate::{
    attempt::Moment,
    emit::{Emitter, Labels, callback_error, py_float},
    labels::{LabelContext, LabelValues, Settings},
    store::{Op, Store, StoreError},
    wire::{is_py_number, is_truthy, or_empty, py_str, py_type_name},
};

/// The Python exception class an op failed with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// `ValueError`.
    Value,
    /// `KeyError`.
    Key,
    /// `TypeError`.
    Type,
    /// `RuntimeError`.
    Runtime,
}

/// Why an op failed, as the exception Python's logger raises there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpError {
    /// The exception's class.
    pub kind: ErrorKind,
    /// The exception's text.
    pub message: String,
}

impl OpError {
    fn value(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Value,
            message: message.into(),
        }
    }
}

impl From<StoreError> for OpError {
    fn from(error: StoreError) -> Self {
        let kind = match error {
            StoreError::MostRecent(_) => ErrorKind::Runtime,
            StoreError::Missing => ErrorKind::Key,
            _ => ErrorKind::Value,
        };
        Self {
            kind,
            message: error.to_string(),
        }
    }
}

impl From<litellm_callbacks::CallbackError> for OpError {
    fn from(error: litellm_callbacks::CallbackError) -> Self {
        let message = match error {
            litellm_callbacks::CallbackError::Failed(message) => message,
            other => other.to_string(),
        };
        if let Some(key) = message.strip_prefix("KeyError: ") {
            return Self {
                kind: ErrorKind::Key,
                message: key.trim_matches('\'').to_owned(),
            };
        }
        if let Some(rest) = message.strip_prefix("TypeError: ") {
            return Self {
                kind: ErrorKind::Type,
                message: rest.to_owned(),
            };
        }
        if let Some(rest) = message.strip_prefix("ValueError: ") {
            return Self::value(rest);
        }
        if message.contains("must not be used with the mostrecent mode") {
            return Self {
                kind: ErrorKind::Runtime,
                message,
            };
        }
        Self::value(message)
    }
}

/// The name of an op, as [`apply`] reads it.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, strum::EnumString, strum::IntoStaticStr, strum::VariantArray,
)]
pub enum OpName {
    /// `deployment_state`.
    #[strum(serialize = "deployment_state")]
    DeploymentState,
    /// `deployment_failure`.
    #[strum(serialize = "deployment_failure")]
    DeploymentFailure,
    /// `cooled_down`.
    #[strum(serialize = "cooled_down")]
    CooledDown,
    /// `guardrail`.
    #[strum(serialize = "guardrail")]
    Guardrail,
    /// `guardrail_action`.
    #[strum(serialize = "guardrail_action")]
    GuardrailAction,
    /// `managed_batch_created`.
    #[strum(serialize = "managed_batch_created")]
    ManagedBatchCreated,
    /// `managed_file_created`.
    #[strum(serialize = "managed_file_created")]
    ManagedFileCreated,
    /// `managed_file_size`.
    #[strum(serialize = "managed_file_size")]
    ManagedFileSize,
    /// `managed_batch_duration`.
    #[strum(serialize = "managed_batch_duration")]
    ManagedBatchDuration,
    /// `managed_file_deleted`.
    #[strum(serialize = "managed_file_deleted")]
    ManagedFileDeleted,
    /// `check_batch_cost_run`.
    #[strum(serialize = "check_batch_cost_run")]
    CheckBatchCostRun,
    /// `check_batch_cost_error`.
    #[strum(serialize = "check_batch_cost_error")]
    CheckBatchCostError,
    /// `callback_failure`.
    #[strum(serialize = "callback_failure")]
    CallbackFailure,
    /// `provider_budget`.
    #[strum(serialize = "provider_budget")]
    ProviderBudget,
    /// `spend_capture_rate`.
    #[strum(serialize = "spend_capture_rate")]
    SpendCaptureRate,
    /// `dynamic_limiter_share`.
    #[strum(serialize = "dynamic_limiter_share")]
    DynamicLimiterShare,
    /// `dynamic_limiter_throttled`.
    #[strum(serialize = "dynamic_limiter_throttled")]
    DynamicLimiterThrottled,
    /// `fallback`.
    #[strum(serialize = "fallback")]
    Fallback,
    /// `proxy_failure`.
    #[strum(serialize = "proxy_failure")]
    ProxyFailure,
    /// `billed_failure`.
    #[strum(serialize = "billed_failure")]
    BilledFailure,
    /// `budget`.
    #[strum(serialize = "budget")]
    Budget,
    /// `team_members`.
    #[strum(serialize = "team_members")]
    TeamMembers,
    /// `counts`.
    #[strum(serialize = "counts")]
    Counts,
    /// `router_remaining`.
    #[strum(serialize = "router_remaining")]
    RouterRemaining,
}

type OpResult = Result<(), OpError>;

/// Whether a fact is Python's `True`, which a fact compared with `== True` has to be.
fn is_true<'de, D: Deserializer<'de>>(deserializer: D) -> Result<bool, D::Error> {
    Ok(Value::deserialize(deserializer)? == Value::Bool(true))
}

/// A fact the op reads only when it is given, kept apart from a given `None`.
fn deserialize_given<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Value>, D::Error> {
    Value::deserialize(deserializer).map(Some)
}

/// `set_litellm_deployment_state`.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct DeploymentState {
    /// The `litellm_model_name` label.
    pub litellm_model_name: Value,
    /// The `model_id` label.
    pub model_id: Value,
    /// The `api_base` label.
    pub api_base: Value,
    /// The `api_provider` label.
    pub api_provider: Value,
    /// The state the gauge is set to: 0 healthy, 1 partial outage, 2 complete outage.
    pub state: Value,
}

/// `set_deployment_failure_metrics`: a request to a deployment, and whether it raised.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct DeploymentFailure {
    /// The `UserAPIKeyLabelValues` the labels are picked from.
    pub values: LabelValues,
    /// Whether the request raised.
    #[serde(deserialize_with = "is_true")]
    pub has_exception: bool,
    /// Whether the provider answered an image prompt without an image, billing the call as
    /// served, so it counts as one of the deployment's successes.
    #[serde(deserialize_with = "is_true")]
    pub refused_prompt: bool,
}

/// `increment_deployment_cooled_down` and `increment_deployment_pod_cooled_down`: a deployment, or
/// one Kubernetes pod of it, cooled down.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct CooledDown {
    /// Whether only one pod cooled down while the deployment kept serving.
    pub is_pod: bool,
    /// The `UserAPIKeyLabelValues` the labels are picked from.
    pub values: LabelValues,
}

/// `_record_guardrail_metrics`: one guardrail run.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct Guardrail {
    /// The `guardrail_name` label.
    pub guardrail_name: Value,
    /// The `status` label.
    pub status: Value,
    /// The `error_type` label.
    pub error_type: Value,
    /// The `hook_type` label.
    pub hook_type: Value,
    /// How long the guardrail ran.
    pub latency_seconds: Value,
}

/// `record_guardrail_action_metrics`: one guardrail action outcome.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct GuardrailAction {
    /// The `guardrail_name` label.
    pub guardrail_name: Value,
    /// The `action` label (`masked`, `blocked`, `passed`, `flagged`, `intervened`, `error`).
    pub action: Value,
    /// Opt-in `pattern_name` label (matched pattern or entity name, omitted when disabled).
    pub pattern_name: Option<Value>,
    /// The `team_alias` label.
    pub team_alias: Value,
    /// Opt-in `api_key_alias` label (omitted when disabled).
    pub api_key_alias: Option<Value>,
    /// The `hook_type` label.
    pub hook_type: Value,
}

/// A managed batch or file created, and who created it.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct ManagedCreated {
    /// The `model` label.
    pub model: Value,
    /// The `api_provider` label.
    pub api_provider: Value,
    /// The `user` label.
    pub user: Value,
    /// The `user_email` label.
    pub user_email: Value,
    /// The `api_key_alias` label.
    pub api_key_alias: Value,
}

/// The size of a managed file created.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct ManagedFileSize {
    /// The `purpose` label.
    pub purpose: Value,
    /// The `file_type` label.
    pub file_type: Value,
    /// The `model` label.
    pub model: Value,
    /// The `api_provider` label.
    pub api_provider: Value,
    /// The `user` label.
    pub user: Value,
    /// The file's size.
    pub size_bytes: Value,
}

/// How long a managed batch ran.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct ManagedBatchDuration {
    /// The `model` label.
    pub model: Value,
    /// The `api_provider` label.
    pub api_provider: Value,
    /// How long the batch ran.
    pub duration_seconds: Value,
}

/// A managed file deleted, and how the deletion ended.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct ManagedFileDeleted {
    /// The `result` label.
    pub result: Value,
}

/// One run of the batch cost check: when it ran, the jobs it polled, and the
/// `(model, api_provider)` pairs it processed.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct CheckBatchCostRun {
    /// The time it ran, in seconds since the epoch.
    pub now: Value,
    /// How many jobs it polled.
    pub jobs_polled: Value,
    /// The `(model, api_provider)` pairs of the jobs it processed.
    pub processed_models: Value,
}

/// An error the batch cost check raised.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct CheckBatchCostError {
    /// The `error_type` label.
    pub error_type: Value,
}

/// `increment_callback_logging_failure`: a callback that failed to log.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct CallbackFailure {
    /// The `callback_name` label.
    pub callback_name: Value,
}

/// `track_provider_remaining_budget`.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct ProviderBudget {
    /// The `provider` label.
    pub provider: Value,
    /// The provider's budget, `None` for none.
    pub budget_limit: Value,
    /// What has been spent.
    pub spend: Value,
}

/// The share of a provider's spend the proxy captured.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct SpendCaptureRate {
    /// The `api_provider` label.
    pub api_provider: Value,
    /// The share captured, `None` when unknown.
    pub capture_rate: Value,
}

/// The labels the dynamic rate limiter's metrics share.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct LimiterLabels {
    /// The `model_group` label.
    pub model_group: Value,
    /// The `team` label.
    pub team: Value,
    /// The `team_alias` label.
    pub team_alias: Value,
    /// The `hashed_api_key` label.
    pub hashed_api_key: Value,
    /// The `api_key_alias` label.
    pub api_key_alias: Value,
    /// The `customer_org_id` label.
    pub customer_org_id: Value,
    /// The `customer_org_alias` label.
    pub customer_org_alias: Value,
    /// The `priority` label.
    pub priority: Value,
}

/// The tokens the dynamic rate limiter shares out to, and lends, one priority.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct DynamicLimiterShare {
    /// The labels the limiter's metrics share.
    #[serde(flatten)]
    pub labels: LimiterLabels,
    /// The tokens the priority is given.
    pub share_tokens: Value,
    /// The tokens the priority borrowed.
    pub borrowed_tokens: Value,
}

/// A request the dynamic rate limiter throttled.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct DynamicLimiterThrottled {
    /// The labels the limiter's metrics share.
    #[serde(flatten)]
    pub labels: LimiterLabels,
    /// The `rate_limit_type` label.
    pub rate_limit_type: Value,
    /// The `reason` label.
    pub reason: Value,
}

/// A fallback the router tried, and whether it succeeded.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct Fallback {
    /// The `UserAPIKeyLabelValues` the labels are picked from.
    pub values: LabelValues,
    /// Whether the fallback succeeded.
    #[serde(rename = "success", deserialize_with = "is_true")]
    pub is_success: bool,
}

/// `async_post_call_failure_hook`: a request the proxy answered with an error.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct ProxyFailure {
    /// The `UserAPIKeyLabelValues` the labels are picked from.
    pub values: LabelValues,
}

/// `_increment_billed_row_metrics`: the spend and tokens a failed call was charged.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct BilledFailure {
    /// The `UserAPIKeyLabelValues` of the deployment the call was charged on.
    pub values: LabelValues,
    /// What the call was billed.
    pub spend: Value,
    /// The tokens billed.
    pub total_tokens: Value,
    /// The input tokens billed.
    pub input_tokens: Value,
    /// The output tokens billed.
    pub output_tokens: Value,
}

/// One entity's budget: what is left of it, its maximum, and the hours until it resets.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct Budget {
    /// `team`, `org`, `api_key`, `user` or `customer`.
    pub entity: Value,
    /// The `UserAPIKeyLabelValues` the labels are picked from.
    pub values: LabelValues,
    /// The budget, `None` for none.
    pub max_budget: Value,
    /// What has been spent.
    pub spend: Value,
    /// A [`Moment`], or `None`.
    pub budget_reset_at: Value,
    /// A [`Moment`], which a reset time needs.
    pub now: Value,
}

/// How many members a team has.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct TeamMembers {
    /// The `UserAPIKeyLabelValues` the labels are picked from.
    pub values: LabelValues,
    /// How many members.
    pub count: Value,
}

/// The proxy's user and team counts, each set only when given.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct Counts {
    /// How many users there are.
    #[serde(deserialize_with = "deserialize_given")]
    pub total_users: Option<Value>,
    /// How many users are active.
    #[serde(deserialize_with = "deserialize_given")]
    pub active_users: Option<Value>,
    /// How many teams there are.
    #[serde(deserialize_with = "deserialize_given")]
    pub teams: Option<Value>,
}

/// The tokens and requests a deployment has left in its rate limit window.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct RouterRemaining {
    /// The `UserAPIKeyLabelValues` the labels are picked from.
    pub values: LabelValues,
    /// The tokens left, `None` when unknown.
    pub tokens: Value,
    /// The requests left, `None` when unknown.
    pub requests: Value,
}

/// An op and its facts. A fact typed [`Value`] is read as Python reads the value the logger is
/// called with, so a value of the wrong type fails as Python does.
#[derive(Clone, Debug, PartialEq)]
pub enum OpFacts {
    /// The `deployment_state` op.
    DeploymentState(DeploymentState),
    /// The `deployment_failure` op.
    DeploymentFailure(DeploymentFailure),
    /// The `cooled_down` op.
    CooledDown(CooledDown),
    /// The `guardrail` op.
    Guardrail(Guardrail),
    /// The `guardrail_action` op.
    GuardrailAction(GuardrailAction),
    /// The `managed_batch_created` op.
    ManagedBatchCreated(ManagedCreated),
    /// The `managed_file_created` op.
    ManagedFileCreated(ManagedCreated),
    /// The `managed_file_size` op.
    ManagedFileSize(ManagedFileSize),
    /// The `managed_batch_duration` op.
    ManagedBatchDuration(ManagedBatchDuration),
    /// The `managed_file_deleted` op.
    ManagedFileDeleted(ManagedFileDeleted),
    /// The `check_batch_cost_run` op.
    CheckBatchCostRun(CheckBatchCostRun),
    /// The `check_batch_cost_error` op.
    CheckBatchCostError(CheckBatchCostError),
    /// The `callback_failure` op.
    CallbackFailure(CallbackFailure),
    /// The `provider_budget` op.
    ProviderBudget(ProviderBudget),
    /// The `spend_capture_rate` op.
    SpendCaptureRate(SpendCaptureRate),
    /// The `dynamic_limiter_share` op.
    DynamicLimiterShare(DynamicLimiterShare),
    /// The `dynamic_limiter_throttled` op.
    DynamicLimiterThrottled(DynamicLimiterThrottled),
    /// The `fallback` op.
    Fallback(Fallback),
    /// The `proxy_failure` op.
    ProxyFailure(ProxyFailure),
    /// The `billed_failure` op.
    BilledFailure(BilledFailure),
    /// The `budget` op.
    Budget(Budget),
    /// The `team_members` op.
    TeamMembers(TeamMembers),
    /// The `counts` op.
    Counts(Counts),
    /// The `router_remaining` op.
    RouterRemaining(RouterRemaining),
}

impl OpFacts {
    /// The op's name.
    pub const fn name(&self) -> OpName {
        match self {
            Self::DeploymentState(_) => OpName::DeploymentState,
            Self::DeploymentFailure(_) => OpName::DeploymentFailure,
            Self::CooledDown(_) => OpName::CooledDown,
            Self::Guardrail(_) => OpName::Guardrail,
            Self::GuardrailAction(_) => OpName::GuardrailAction,
            Self::ManagedBatchCreated(_) => OpName::ManagedBatchCreated,
            Self::ManagedFileCreated(_) => OpName::ManagedFileCreated,
            Self::ManagedFileSize(_) => OpName::ManagedFileSize,
            Self::ManagedBatchDuration(_) => OpName::ManagedBatchDuration,
            Self::ManagedFileDeleted(_) => OpName::ManagedFileDeleted,
            Self::CheckBatchCostRun(_) => OpName::CheckBatchCostRun,
            Self::CheckBatchCostError(_) => OpName::CheckBatchCostError,
            Self::CallbackFailure(_) => OpName::CallbackFailure,
            Self::ProviderBudget(_) => OpName::ProviderBudget,
            Self::SpendCaptureRate(_) => OpName::SpendCaptureRate,
            Self::DynamicLimiterShare(_) => OpName::DynamicLimiterShare,
            Self::DynamicLimiterThrottled(_) => OpName::DynamicLimiterThrottled,
            Self::Fallback(_) => OpName::Fallback,
            Self::ProxyFailure(_) => OpName::ProxyFailure,
            Self::BilledFailure(_) => OpName::BilledFailure,
            Self::Budget(_) => OpName::Budget,
            Self::TeamMembers(_) => OpName::TeamMembers,
            Self::Counts(_) => OpName::Counts,
            Self::RouterRemaining(_) => OpName::RouterRemaining,
        }
    }

    /// The facts of op `name` read from `facts`.
    fn read(name: OpName, facts: &Value) -> Result<Self, serde_json::Error> {
        Ok(match name {
            OpName::DeploymentState => Self::DeploymentState(Deserialize::deserialize(facts)?),
            OpName::DeploymentFailure => Self::DeploymentFailure(Deserialize::deserialize(facts)?),
            OpName::CooledDown => Self::CooledDown(Deserialize::deserialize(facts)?),
            OpName::Guardrail => Self::Guardrail(Deserialize::deserialize(facts)?),
            OpName::GuardrailAction => Self::GuardrailAction(Deserialize::deserialize(facts)?),
            OpName::ManagedBatchCreated => {
                Self::ManagedBatchCreated(Deserialize::deserialize(facts)?)
            }
            OpName::ManagedFileCreated => {
                Self::ManagedFileCreated(Deserialize::deserialize(facts)?)
            }
            OpName::ManagedFileSize => Self::ManagedFileSize(Deserialize::deserialize(facts)?),
            OpName::ManagedBatchDuration => {
                Self::ManagedBatchDuration(Deserialize::deserialize(facts)?)
            }
            OpName::ManagedFileDeleted => {
                Self::ManagedFileDeleted(Deserialize::deserialize(facts)?)
            }
            OpName::CheckBatchCostRun => Self::CheckBatchCostRun(Deserialize::deserialize(facts)?),
            OpName::CheckBatchCostError => {
                Self::CheckBatchCostError(Deserialize::deserialize(facts)?)
            }
            OpName::CallbackFailure => Self::CallbackFailure(Deserialize::deserialize(facts)?),
            OpName::ProviderBudget => Self::ProviderBudget(Deserialize::deserialize(facts)?),
            OpName::SpendCaptureRate => Self::SpendCaptureRate(Deserialize::deserialize(facts)?),
            OpName::DynamicLimiterShare => {
                Self::DynamicLimiterShare(Deserialize::deserialize(facts)?)
            }
            OpName::DynamicLimiterThrottled => {
                Self::DynamicLimiterThrottled(Deserialize::deserialize(facts)?)
            }
            OpName::Fallback => Self::Fallback(Deserialize::deserialize(facts)?),
            OpName::ProxyFailure => Self::ProxyFailure(Deserialize::deserialize(facts)?),
            OpName::BilledFailure => Self::BilledFailure(Deserialize::deserialize(facts)?),
            OpName::Budget => Self::Budget(Deserialize::deserialize(facts)?),
            OpName::TeamMembers => Self::TeamMembers(Deserialize::deserialize(facts)?),
            OpName::Counts => Self::Counts(Deserialize::deserialize(facts)?),
            OpName::RouterRemaining => Self::RouterRemaining(Deserialize::deserialize(facts)?),
        })
    }
}

/// `float(value)` of a fact, failing as Python does.
fn number(value: &Value) -> Result<f64, OpError> {
    Ok(py_float(value)?)
}

/// A fact added to a histogram with `+=`, which takes only a number or a `bool`.
fn observation_value(value: &Value) -> Result<f64, OpError> {
    match value {
        Value::Bool(_) => number(value),
        _ if is_py_number(value) => number(value),
        other => Err(OpError {
            kind: ErrorKind::Type,
            message: format!(
                "unsupported operand type(s) for +=: 'float' and '{}'",
                py_type_name(other)
            ),
        }),
    }
}

/// `value or "none"`.
fn or_none(value: &Value) -> Value {
    if is_truthy(value) {
        value.clone()
    } else {
        Value::from("none")
    }
}

fn hours_until(reset_at: Moment, now: Moment) -> Result<f64, OpError> {
    if reset_at.is_aware != now.is_aware {
        return Err(OpError {
            kind: ErrorKind::Type,
            message: "can't subtract offset-naive and offset-aware datetimes".into(),
        });
    }
    #[allow(clippy::cast_precision_loss)]
    let seconds = (reset_at.us - now.us) as f64 / 1_000_000.0;
    Ok(seconds / 3600.0)
}

fn remaining_budget(max_budget: &Value, spend: &Value) -> Result<f64, OpError> {
    if max_budget.is_null() {
        return Ok(f64::INFINITY);
    }
    let max = py_float(max_budget)?;
    if spend.is_null() {
        return Ok(max);
    }
    Ok(max - py_float(spend)?)
}

/// A [`Moment`] fact, `None` when it is `None`.
fn moment(raw: &Value) -> Result<Option<Moment>, OpError> {
    if raw.is_null() {
        return Ok(None);
    }
    serde_json::from_value(raw.clone())
        .map(Some)
        .map_err(|error| OpError::value(error.to_string()))
}

/// The ops over one store with the logger's settings.
struct Ops<'a> {
    store: &'a Store,
    settings: &'a Settings,
}

impl Ops<'_> {
    const fn emit(&self) -> Emitter<'_> {
        Emitter {
            store: self.store,
            settings: self.settings,
        }
    }

    fn has_family(&self, metric: &str) -> bool {
        self.store.family(metric).is_some()
    }

    fn record_named(&self, metric: &str, pairs: &[(&str, Value)], op: Op) -> OpResult {
        self.record_named_with(metric, pairs, || Ok(op))
    }

    fn record_named_with(
        &self,
        metric: &str,
        pairs: &[(&str, Value)],
        op: impl FnOnce() -> Result<Op, OpError>,
    ) -> OpResult {
        let labels = Labels {
            names: pairs.iter().map(|(name, _)| (*name).to_owned()).collect(),
            values: pairs.iter().map(|(_, value)| Some(py_str(value))).collect(),
        };
        self.emit().record_with(metric, &labels, op, false)
    }

    fn record_positional(&self, metric: &str, values: &[String], op: Op) -> OpResult {
        self.record_positional_with(metric, values, || Ok(op))
    }

    fn record_positional_with(
        &self,
        metric: &str,
        values: &[String],
        op: impl FnOnce() -> Result<Op, OpError>,
    ) -> OpResult {
        let Some(id) = self.store.family(metric) else {
            return Ok(());
        };
        let target = self.store.labels(id, values)?;
        self.store.apply(id, &target, op()?)?;
        Ok(())
    }

    fn record_labelled(
        &self,
        metric: &str,
        values: &LabelValues,
        op: Op,
        track_end_user: bool,
    ) -> OpResult {
        self.record_labelled_with(metric, values, || Ok(op), track_end_user)
    }

    fn record_labelled_with(
        &self,
        metric: &str,
        values: &LabelValues,
        op: impl FnOnce() -> Result<Op, OpError>,
        track_end_user: bool,
    ) -> OpResult {
        let context = self.context(values)?;
        let labels = self.emit().labels(metric, &context);
        self.emit().record_with(metric, &labels, op, track_end_user)
    }

    fn context(&self, values: &LabelValues) -> Result<LabelContext, OpError> {
        values
            .checked_context(self.settings)
            .map_err(|message| callback_error(message).into())
    }

    fn deployment_state(&self, facts: &DeploymentState) -> OpResult {
        let values = LabelValues::default()
            .with("litellm_model_name", facts.litellm_model_name.clone())
            .with("model_id", facts.model_id.clone())
            .with("api_base", facts.api_base.clone())
            .with("api_provider", facts.api_provider.clone());
        self.record_labelled_with(
            "litellm_deployment_state",
            &values,
            || Ok(Op::Set(number(&facts.state)?)),
            false,
        )
    }

    /// A failed call counted against its deployment. A provider that answered an image prompt
    /// without an image billed the call as served, so it counts as one of its successes.
    fn deployment_failure(&self, facts: &DeploymentFailure) -> OpResult {
        let counted = if facts.refused_prompt {
            Some("litellm_deployment_success_responses")
        } else if facts.has_exception {
            Some("litellm_deployment_failure_responses")
        } else {
            None
        };
        if let Some(metric) = counted {
            self.record_labelled(metric, &facts.values, Op::Inc(1.0), true)?;
        }
        self.record_labelled(
            "litellm_deployment_total_requests",
            &facts.values,
            Op::Inc(1.0),
            true,
        )
    }

    fn cooled_down(&self, facts: &CooledDown) -> OpResult {
        let metric = if facts.is_pod {
            "litellm_deployment_pod_cooled_down"
        } else {
            "litellm_deployment_cooled_down"
        };
        self.record_labelled(metric, &facts.values, Op::Inc(1.0), false)
    }

    fn guardrail(&self, facts: &Guardrail) -> OpResult {
        let name = &facts.guardrail_name;
        let status = &facts.status;
        let error_type = &facts.error_type;
        let hook_type = &facts.hook_type;
        if self.has_family("litellm_guardrail_latency_seconds") {
            self.record_named_with(
                "litellm_guardrail_latency_seconds",
                &[
                    ("guardrail_name", name.clone()),
                    ("status", status.clone()),
                    ("error_type", or_none(error_type)),
                    ("hook_type", hook_type.clone()),
                ],
                || Ok(Op::Observe(number(&facts.latency_seconds)?)),
            )?;
        }
        self.record_named(
            "litellm_guardrail_requests_total",
            &[
                ("guardrail_name", name.clone()),
                ("status", status.clone()),
                ("hook_type", hook_type.clone()),
            ],
            Op::Inc(1.0),
        )?;
        if status.as_str() == Some("error") && is_truthy(error_type) {
            self.record_named(
                "litellm_guardrail_errors_total",
                &[
                    ("guardrail_name", name.clone()),
                    ("error_type", error_type.clone()),
                    ("hook_type", hook_type.clone()),
                ],
                Op::Inc(1.0),
            )?;
        }
        Ok(())
    }

    fn guardrail_action(&self, facts: &GuardrailAction) -> OpResult {
        let Some(id) = self.store.family("litellm_guardrail_actions_total") else {
            return Ok(());
        };
        let registered = self.store.labelnames(id);
        let mut pairs: Vec<(&str, Value)> = Vec::with_capacity(registered.len());
        pairs.push(("guardrail_name", facts.guardrail_name.clone()));
        pairs.push(("action", facts.action.clone()));
        if registered.iter().any(|name| name == "pattern_name") {
            pairs.push((
                "pattern_name",
                facts
                    .pattern_name
                    .clone()
                    .unwrap_or_else(|| Value::String(String::new())),
            ));
        }
        pairs.push(("team_alias", facts.team_alias.clone()));
        if registered.iter().any(|name| name == "api_key_alias") {
            pairs.push((
                "api_key_alias",
                facts
                    .api_key_alias
                    .clone()
                    .unwrap_or_else(|| Value::String(String::new())),
            ));
        }
        pairs.push(("hook_type", facts.hook_type.clone()));
        self.record_named("litellm_guardrail_actions_total", &pairs, Op::Inc(1.0))
    }

    fn managed_created(&self, metric: &str, facts: &ManagedCreated) -> OpResult {
        self.record_named(
            metric,
            &[
                ("model", facts.model.clone()),
                ("api_provider", facts.api_provider.clone()),
                ("user", facts.user.clone()),
                ("user_email", facts.user_email.clone()),
                ("api_key_alias", facts.api_key_alias.clone()),
            ],
            Op::Inc(1.0),
        )
    }

    fn managed_file_size(&self, facts: &ManagedFileSize) -> OpResult {
        if !self.has_family("litellm_managed_file_size_bytes") {
            return Ok(());
        }
        self.record_named_with(
            "litellm_managed_file_size_bytes",
            &[
                ("purpose", facts.purpose.clone()),
                ("file_type", facts.file_type.clone()),
                ("model", or_empty(&facts.model)),
                ("api_provider", or_empty(&facts.api_provider)),
                ("user", or_empty(&facts.user)),
            ],
            || Ok(Op::Set(number(&facts.size_bytes)?)),
        )
    }

    fn managed_batch_duration(&self, facts: &ManagedBatchDuration) -> OpResult {
        if !self.has_family("litellm_managed_batch_duration_seconds") {
            return Ok(());
        }
        self.record_named_with(
            "litellm_managed_batch_duration_seconds",
            &[
                ("model", or_empty(&facts.model)),
                ("api_provider", or_empty(&facts.api_provider)),
            ],
            || Ok(Op::Observe(observation_value(&facts.duration_seconds)?)),
        )
    }

    fn managed_file_deleted(&self, facts: &ManagedFileDeleted) -> OpResult {
        self.record_named(
            "litellm_managed_file_deleted_total",
            &[("result", facts.result.clone())],
            Op::Inc(1.0),
        )
    }

    fn check_batch_cost_run(&self, facts: &CheckBatchCostRun) -> OpResult {
        if self.has_family("litellm_check_batch_cost_last_run_timestamp") {
            self.record_positional(
                "litellm_check_batch_cost_last_run_timestamp",
                &[],
                Op::Set(number(&facts.now)?),
            )?;
        }
        if self.has_family("litellm_check_batch_cost_jobs_polled") {
            self.record_positional(
                "litellm_check_batch_cost_jobs_polled",
                &[],
                Op::Set(number(&facts.jobs_polled)?),
            )?;
        }
        if let Value::Array(models) = &facts.processed_models {
            for pair in models {
                let (model, provider) = match pair {
                    Value::Array(items) if items.len() == 2 => (&items[0], &items[1]),
                    _ => return Err(OpError::value("not enough values to unpack")),
                };
                self.record_named(
                    "litellm_check_batch_cost_jobs_processed_total",
                    &[
                        ("model", or_empty(model)),
                        ("api_provider", or_empty(provider)),
                    ],
                    Op::Inc(1.0),
                )?;
            }
        }
        Ok(())
    }

    fn check_batch_cost_error(&self, facts: &CheckBatchCostError) -> OpResult {
        self.record_named(
            "litellm_check_batch_cost_errors_total",
            &[("error_type", facts.error_type.clone())],
            Op::Inc(1.0),
        )
    }

    fn callback_failure(&self, facts: &CallbackFailure) -> OpResult {
        self.record_named(
            "litellm_callback_logging_failures_metric",
            &[("callback_name", facts.callback_name.clone())],
            Op::Inc(1.0),
        )
    }

    fn provider_budget(&self, facts: &ProviderBudget) -> OpResult {
        self.record_positional_with(
            "litellm_provider_remaining_budget_metric",
            &[py_str(&facts.provider)],
            || {
                Ok(Op::Set(remaining_budget(
                    &facts.budget_limit,
                    &facts.spend,
                )?))
            },
        )
    }

    fn spend_capture_rate(&self, facts: &SpendCaptureRate) -> OpResult {
        let metric = "litellm_spend_capture_rate";
        let values = LabelValues::default().with("api_provider", facts.api_provider.clone());
        let rate = &facts.capture_rate;
        let value = || -> Result<Op, OpError> {
            Ok(Op::Set(if rate.is_null() {
                f64::NAN
            } else {
                py_float(rate)?
            }))
        };
        let labels = self.emit().labels(metric, &self.context(&values)?);
        if labels.names.is_empty() {
            return self.record_positional_with(metric, &[], value);
        }
        self.emit().record_with(metric, &labels, value, false)
    }

    fn dynamic_limiter_share(&self, facts: &DynamicLimiterShare) -> OpResult {
        let values = facts.labels.values();
        for (metric, amount) in [
            ("litellm_dynamic_limiter_share_tokens", &facts.share_tokens),
            (
                "litellm_dynamic_limiter_borrowed_tokens",
                &facts.borrowed_tokens,
            ),
        ] {
            if !self.has_family(metric) {
                continue;
            }
            self.record_labelled_with(metric, &values, || Ok(Op::Set(number(amount)?)), false)?;
        }
        Ok(())
    }

    fn dynamic_limiter_throttled(&self, facts: &DynamicLimiterThrottled) -> OpResult {
        let values = facts
            .labels
            .values()
            .with("rate_limit_type", facts.rate_limit_type.clone())
            .with("reason", facts.reason.clone());
        self.record_labelled(
            "litellm_dynamic_limiter_throttled_total",
            &values,
            Op::Inc(1.0),
            true,
        )
    }

    fn fallback(&self, facts: &Fallback) -> OpResult {
        let metric = if facts.is_success {
            "litellm_deployment_successful_fallbacks"
        } else {
            "litellm_deployment_failed_fallbacks"
        };
        self.record_labelled(metric, &facts.values, Op::Inc(1.0), true)
    }

    fn router_remaining(&self, facts: &RouterRemaining) -> OpResult {
        for (amount, metric) in [
            (&facts.tokens, "litellm_remaining_tokens_metric"),
            (&facts.requests, "litellm_remaining_requests_metric"),
        ] {
            if !amount.is_null() {
                self.record_labelled_with(
                    metric,
                    &facts.values,
                    || Ok(Op::Set(number(amount)?)),
                    false,
                )?;
            }
        }
        Ok(())
    }

    fn proxy_failure(&self, facts: &ProxyFailure) -> OpResult {
        self.record_labelled(
            "litellm_proxy_failed_requests_metric",
            &facts.values,
            Op::Inc(1.0),
            true,
        )?;
        self.record_labelled(
            "litellm_proxy_total_requests_metric",
            &facts.values,
            Op::Inc(1.0),
            true,
        )
    }

    fn billed_failure(&self, billed: &BilledFailure) -> OpResult {
        for (amount, metric) in [
            (&billed.spend, "litellm_spend_metric"),
            (&billed.total_tokens, "litellm_total_tokens_metric"),
            (&billed.input_tokens, "litellm_input_tokens_metric"),
            (&billed.output_tokens, "litellm_output_tokens_metric"),
        ] {
            let amount = py_float(amount)?;
            self.record_labelled(metric, &billed.values, Op::Inc(amount), true)?;
        }
        Ok(())
    }

    fn budget(&self, facts: &Budget) -> OpResult {
        let entity = py_str(&facts.entity);
        let (remaining, max, hours) = match entity.as_str() {
            "team" => (
                "litellm_remaining_team_budget_metric",
                "litellm_team_max_budget_metric",
                "litellm_team_budget_remaining_hours_metric",
            ),
            "org" => (
                "litellm_remaining_org_budget_metric",
                "litellm_org_max_budget_metric",
                "litellm_org_budget_remaining_hours_metric",
            ),
            "api_key" => (
                "litellm_remaining_api_key_budget_metric",
                "litellm_api_key_max_budget_metric",
                "litellm_api_key_budget_remaining_hours_metric",
            ),
            "user" => (
                "litellm_remaining_user_budget_metric",
                "litellm_user_max_budget_metric",
                "litellm_user_budget_remaining_hours_metric",
            ),
            "customer" => (
                "litellm_remaining_customer_budget_metric",
                "litellm_customer_max_budget_metric",
                "litellm_customer_budget_remaining_hours_metric",
            ),
            other => return Err(OpError::value(format!("unknown budget entity {other}"))),
        };
        let context = self.context(&facts.values)?;
        let is_customer = entity == "customer";
        let mut labels = self.emit().labels(remaining, &context);
        if is_customer {
            let end_user = labels.names.iter().position(|name| name == "end_user");
            if end_user
                .and_then(|position| labels.values[position].as_ref())
                .is_none()
            {
                return Ok(());
            }
        }
        let max_budget = &facts.max_budget;
        self.emit().record_with(
            remaining,
            &labels,
            || Ok::<_, OpError>(Op::Set(remaining_budget(max_budget, &facts.spend)?)),
            is_customer,
        )?;
        if !max_budget.is_null() {
            if !is_customer {
                labels = self.emit().labels(max, &context);
            }
            if self.has_family(max) {
                self.emit().record_with(
                    max,
                    &labels,
                    || Ok::<_, OpError>(Op::Set(py_float(max_budget)?)),
                    is_customer,
                )?;
            }
        }
        if let Some(reset_at) = moment(&facts.budget_reset_at)? {
            let now = moment(&facts.now)?.ok_or_else(|| OpError::value("now is required"))?;
            if !is_customer && entity != "api_key" {
                labels = self.emit().labels(hours, &context);
            }
            self.emit().record_with(
                hours,
                &labels,
                || Ok::<_, OpError>(Op::Set(hours_until(reset_at, now)?)),
                is_customer,
            )?;
        }
        Ok(())
    }

    fn team_members(&self, facts: &TeamMembers) -> OpResult {
        self.record_labelled(
            "litellm_team_members_metric",
            &facts.values,
            Op::Set(number(&facts.count)?),
            false,
        )
    }

    fn counts(&self, facts: &Counts) -> OpResult {
        for (metric, amount) in [
            ("litellm_total_users", &facts.total_users),
            ("litellm_active_users", &facts.active_users),
            ("litellm_teams_count", &facts.teams),
        ] {
            if let Some(amount) = amount {
                self.record_positional(metric, &[], Op::Set(number(amount)?))?;
            }
        }
        Ok(())
    }

    fn run(&self, op: &OpFacts) -> OpResult {
        match op {
            OpFacts::DeploymentState(facts) => self.deployment_state(facts),
            OpFacts::DeploymentFailure(facts) => self.deployment_failure(facts),
            OpFacts::CooledDown(facts) => self.cooled_down(facts),
            OpFacts::Guardrail(facts) => self.guardrail(facts),
            OpFacts::GuardrailAction(facts) => self.guardrail_action(facts),
            OpFacts::ManagedBatchCreated(facts) => {
                self.managed_created("litellm_managed_batch_created_total", facts)
            }
            OpFacts::ManagedFileCreated(facts) => {
                self.managed_created("litellm_managed_file_created_total", facts)
            }
            OpFacts::ManagedFileSize(facts) => self.managed_file_size(facts),
            OpFacts::ManagedBatchDuration(facts) => self.managed_batch_duration(facts),
            OpFacts::ManagedFileDeleted(facts) => self.managed_file_deleted(facts),
            OpFacts::CheckBatchCostRun(facts) => self.check_batch_cost_run(facts),
            OpFacts::CheckBatchCostError(facts) => self.check_batch_cost_error(facts),
            OpFacts::CallbackFailure(facts) => self.callback_failure(facts),
            OpFacts::ProviderBudget(facts) => self.provider_budget(facts),
            OpFacts::SpendCaptureRate(facts) => self.spend_capture_rate(facts),
            OpFacts::DynamicLimiterShare(facts) => self.dynamic_limiter_share(facts),
            OpFacts::DynamicLimiterThrottled(facts) => self.dynamic_limiter_throttled(facts),
            OpFacts::Fallback(facts) => self.fallback(facts),
            OpFacts::ProxyFailure(facts) => self.proxy_failure(facts),
            OpFacts::BilledFailure(facts) => self.billed_failure(facts),
            OpFacts::Budget(facts) => self.budget(facts),
            OpFacts::TeamMembers(facts) => self.team_members(facts),
            OpFacts::Counts(facts) => self.counts(facts),
            OpFacts::RouterRemaining(facts) => self.router_remaining(facts),
        }
    }
}

impl LimiterLabels {
    fn values(&self) -> LabelValues {
        LabelValues::default()
            .with("model_group", self.model_group.clone())
            .with("team", self.team.clone())
            .with("team_alias", self.team_alias.clone())
            .with("hashed_api_key", self.hashed_api_key.clone())
            .with("api_key_alias", self.api_key_alias.clone())
            .with("customer_org_id", self.customer_org_id.clone())
            .with("customer_org_alias", self.customer_org_alias.clone())
            .with("priority", self.priority.clone())
    }
}

/// Records `op` into `store` with the logger's `settings`.
pub fn record(store: &Store, settings: &Settings, op: &OpFacts) -> Result<(), OpError> {
    Ops { store, settings }.run(op)
}

/// Records the op named `op` with `facts`, a JSON object of the op's facts and the logger's
/// settings under `settings`.
pub fn apply(store: &Store, op: &str, facts: &str) -> Result<(), OpError> {
    let name: OpName = op
        .parse()
        .map_err(|_| OpError::value(format!("unknown prometheus op {op}")))?;
    let facts_error =
        |error: serde_json::Error| OpError::value(format!("prometheus op facts: {error}"));
    let facts: Value = serde_json::from_str(facts).map_err(facts_error)?;
    if !facts.is_object() {
        return Err(OpError::value("prometheus op facts: not an object"));
    }
    let settings = match facts.get("settings") {
        Some(settings) => Settings::deserialize(settings).map_err(facts_error)?,
        None => Settings::default(),
    };
    let op = OpFacts::read(name, &facts).map_err(facts_error)?;
    record(store, &settings, &op)
}

#[cfg(test)]
mod tests {
    use rstest::{fixture, rstest};
    use serde_json::json;

    use super::*;
    use crate::{
        store::{FamilySpec, GaugeMode, Kind, ManualClock},
        tracker::SeriesLimits,
    };

    #[fixture]
    fn store() -> Store {
        let store = Store::new(SeriesLimits::default(), Box::new(ManualClock::default()));
        for name in [
            "litellm_deployment_failure_responses",
            "litellm_deployment_total_requests",
        ] {
            store
                .register(FamilySpec {
                    declared: name.to_owned(),
                    documentation: "doc".to_owned(),
                    kind: Kind::Counter,
                    labelnames: vec!["team".to_owned()],
                    excluded: Vec::new(),
                    buckets: Vec::new(),
                    mode: GaugeMode::All,
                    is_wrapped: false,
                    is_overflow_shared: true,
                })
                .unwrap_or_else(|error| panic!("{error}"));
        }
        store
    }

    fn counted(store: &Store, name: &str) -> Vec<(Vec<String>, f64)> {
        let id = store
            .family(name)
            .unwrap_or_else(|| panic!("{name} is registered"));
        store
            .snapshot(id)
            .series
            .into_iter()
            .map(|(values, series)| (values, series.value))
            .collect()
    }

    #[rstest]
    fn an_unknown_op_is_a_value_error(store: Store) {
        assert_eq!(
            apply(&store, "nope", "{}"),
            Err(OpError::value("unknown prometheus op nope"))
        );
    }

    #[rstest]
    #[case::with_exception(true, vec![(vec!["team-1".to_owned()], 1.0)])]
    #[case::without_exception(false, vec![])]
    fn a_deployment_failure_counts_the_request_and_only_a_raised_failure(
        store: Store,
        #[case] has_exception: bool,
        #[case] failures: Vec<(Vec<String>, f64)>,
    ) {
        let facts = json!({"values": {"team": "team-1"}, "has_exception": has_exception});
        assert_eq!(
            apply(&store, "deployment_failure", &facts.to_string()),
            Ok(())
        );
        assert_eq!(
            counted(&store, "litellm_deployment_total_requests"),
            vec![(vec!["team-1".to_owned()], 1.0)]
        );
        assert_eq!(
            counted(&store, "litellm_deployment_failure_responses"),
            failures
        );
    }

    #[rstest]
    fn a_typed_op_records_as_its_json_form_does(store: Store) {
        let op = OpFacts::DeploymentFailure(DeploymentFailure {
            values: LabelValues::default().with("team", json!("team-1")),
            has_exception: true,
            refused_prompt: false,
        });
        assert_eq!(op.name(), OpName::DeploymentFailure);
        assert_eq!(record(&store, &Settings::default(), &op), Ok(()));
        assert_eq!(
            counted(&store, "litellm_deployment_failure_responses"),
            vec![(vec!["team-1".to_owned()], 1.0)]
        );
    }

    #[rstest]
    #[case::default_labels_only(None, None)]
    #[case::populated_opt_in_labels(Some(json!("aws_access_key")), Some(json!("prod-key")))]
    fn a_guardrail_action_op_increments_with_default_labels(
        #[case] pattern_name: Option<Value>,
        #[case] api_key_alias: Option<Value>,
    ) {
        let store = crate::families::default_store(
            SeriesLimits::default(),
            Box::new(ManualClock::default()),
            None,
            false,
        )
        .unwrap_or_else(|error| panic!("{error}"));
        let op = OpFacts::GuardrailAction(GuardrailAction {
            guardrail_name: json!("secret-redaction"),
            action: json!("masked"),
            pattern_name,
            team_alias: json!("platform-eng"),
            api_key_alias,
            hook_type: json!("pre_call"),
        });
        assert_eq!(op.name(), OpName::GuardrailAction);
        assert_eq!(record(&store, &Settings::default(), &op), Ok(()));
        assert_eq!(
            counted(&store, "litellm_guardrail_actions_total"),
            vec![(
                vec![
                    "secret-redaction".to_owned(),
                    "masked".to_owned(),
                    "platform-eng".to_owned(),
                    "pre_call".to_owned(),
                ],
                1.0,
            )]
        );
    }

    #[rstest]
    #[case::list("[]")]
    #[case::text("\"x\"")]
    fn facts_that_are_no_object_are_a_value_error(store: Store, #[case] facts: &str) {
        assert_eq!(
            apply(&store, "deployment_failure", facts).map_err(|error| error.kind),
            Err(ErrorKind::Value)
        );
    }

    #[rstest]
    fn a_billed_failure_counts_only_its_spend_and_tokens() {
        let store = Store::new(SeriesLimits::default(), Box::new(ManualClock::default()));
        for name in [
            "litellm_proxy_failed_requests_metric",
            "litellm_proxy_total_requests_metric",
            "litellm_spend_metric",
            "litellm_total_tokens_metric",
            "litellm_input_tokens_metric",
            "litellm_output_tokens_metric",
        ] {
            store
                .register(FamilySpec {
                    declared: name.to_owned(),
                    documentation: "doc".to_owned(),
                    kind: Kind::Counter,
                    labelnames: vec!["model".to_owned()],
                    excluded: Vec::new(),
                    buckets: Vec::new(),
                    mode: GaugeMode::All,
                    is_wrapped: false,
                    is_overflow_shared: true,
                })
                .unwrap_or_else(|error| panic!("{error}"));
            store.declare_labels(name, vec!["model".to_owned()]);
        }
        let facts = json!({
            "values": {"model": "billed"},
            "spend": 0.25,
            "total_tokens": 30,
            "input_tokens": 10,
            "output_tokens": 20,
        });
        assert_eq!(apply(&store, "billed_failure", &facts.to_string()), Ok(()));
        let billed = |amount| vec![(vec!["billed".to_owned()], amount)];
        assert_eq!(
            [
                "litellm_proxy_failed_requests_metric",
                "litellm_proxy_total_requests_metric",
                "litellm_spend_metric",
                "litellm_total_tokens_metric",
                "litellm_input_tokens_metric",
                "litellm_output_tokens_metric",
            ]
            .map(|name| counted(&store, name)),
            [
                Vec::new(),
                Vec::new(),
                billed(0.25),
                billed(30.0),
                billed(10.0),
                billed(20.0)
            ]
        );
    }

    #[rstest]
    #[case::the_deployment(json!({"values": {"model_id": "model-0"}}), [vec![(vec!["model-0".to_owned()], 1.0)], vec![]])]
    #[case::one_pod(json!({"is_pod": true, "values": {"model_id": "model-0"}}), [vec![], vec![(vec!["model-0".to_owned()], 1.0)]])]
    fn a_cooldown_counts_under_the_metric_of_what_cooled_down(
        #[case] facts: Value,
        #[case] expected: [Vec<(Vec<String>, f64)>; 2],
    ) {
        let names = [
            "litellm_deployment_cooled_down",
            "litellm_deployment_pod_cooled_down",
        ];
        let store = Store::new(SeriesLimits::default(), Box::new(ManualClock::default()));
        for name in names {
            store
                .register(FamilySpec {
                    declared: name.to_owned(),
                    documentation: "doc".to_owned(),
                    kind: Kind::Counter,
                    labelnames: vec!["model_id".to_owned()],
                    excluded: Vec::new(),
                    buckets: Vec::new(),
                    mode: GaugeMode::All,
                    is_wrapped: false,
                    is_overflow_shared: true,
                })
                .unwrap_or_else(|error| panic!("{error}"));
        }
        assert_eq!(apply(&store, "cooled_down", &facts.to_string()), Ok(()));
        assert_eq!(names.map(|name| counted(&store, name)), expected);
    }

    #[rstest]
    fn a_non_string_tag_under_a_wildcard_tag_setting_raises_before_counting(store: Store) {
        let facts = json!({
            "values": {"team": "team-1", "tags": [1]},
            "has_exception": true,
            "settings": {"custom_tags": ["prod-*"]},
        });
        assert_eq!(
            apply(&store, "deployment_failure", &facts.to_string()),
            Err(OpError {
                kind: ErrorKind::Type,
                message: "expected string or bytes-like object, got 'int'".to_owned(),
            })
        );
        assert_eq!(counted(&store, "litellm_deployment_total_requests"), vec![]);
        assert_eq!(
            counted(&store, "litellm_deployment_failure_responses"),
            vec![]
        );
    }
}
