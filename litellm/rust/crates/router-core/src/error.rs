//! The router's errors: [`ConfigError`] when a router is built or changed, [`Error`] when a call
//! or a selection fails, and [`AttemptError`], the typed facts of one failed attempt.

use std::{sync::Arc, time::Duration};

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// The config reached a host step its host does not answer.
    #[error("the host does not answer {step}")]
    NoResponse { step: &'static str },
    #[error("deployment `{model_name}` has invalid litellm_params")]
    InvalidDeployment {
        model_name: String,
        #[source]
        source: serde_json::Error,
    },
    #[error("router_settings.{setting} is invalid")]
    Setting {
        setting: &'static str,
        #[source]
        source: serde_json::Error,
    },
    #[error("deployment id `{id}` is configured more than once")]
    DuplicateId { id: String },
    /// A removal the host's indexes could not finish ([`crate::host_index::RemovalError`]).
    #[error("{0}")]
    Removal(String),
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("the router config is invalid")]
    Config(#[from] ConfigError),
    #[error("no deployment serves model `{model}`")]
    UnknownModel { model: String },
    #[error("no deployment of `{model}` is available")]
    NoHealthyDeployments {
        model: String,
        /// The ids of the deployments the request could route to before the cooldown filter
        /// (`request_deployments`), when the candidate list came up empty; `None` when the
        /// strategy refused every candidate.
        request_ids: Option<Vec<String>>,
    },
    #[error("the attempt failed")]
    Attempt {
        #[source]
        failure: Box<AttemptError>,
        raised_by: RaisedBy,
    },
    /// The host ended the call from inside an attempt ([`crate::AttemptFailure::Refused`]).
    #[error("the host refused the call")]
    Refused(RaisedAt),
    #[error("the routing cache failed")]
    Cache(#[from] litellm_cache::Error),
    #[error("the router was retired")]
    Retired,
    /// A blocked deployment named by its id (`model` is its litellm model).
    #[error("deployment model `{model}` is paused")]
    Paused { model: String },
    /// A pass-through pick named a deployment id without `use_in_pass_through`.
    #[error("deployment `{id}` does not support pass-through")]
    NotPassThrough { id: String },
    /// A pass-through pick of a group with healthy deployments, none of them pass-through.
    #[error("model `{model}` has no pass-through deployment")]
    NoPassThroughDeployments { model: String },
    /// Every deployment `model` resolved to is a pre-routing strategy marker (`auto_router/...`).
    #[error("every deployment of `{model}` is a strategy router marker")]
    OnlyMarkers { model: String },
    /// Every deployment `model` resolved to refuses the request's endpoint
    /// (`eligible_deployments`); `message` names what they serve.
    #[error("{message}")]
    EndpointNotSupported { model: String, message: String },
    /// Every deployment `model` resolved to is split into PTU shares the caller holds none of.
    #[error("deployment `{model}` is reserved for the teams holding a PTU share of it")]
    PtuReserved { model: String },
    /// A proxy admin without a team named a public model name several teams use.
    #[error("model name `{model}` matches deployments from multiple teams")]
    MultipleTeams { model: String },
    #[error("model `{model}` matches deployments from multiple model groups")]
    MultipleModelGroups { model: String },
    /// Every deployment `model` resolved to is reserved for other teams by an active access
    /// window, the first of which ends at `until` (`HH:MM`) in `timezone`.
    #[error("deployment `{model}` is reserved for another team until {until} {timezone}")]
    Reserved {
        model: String,
        until: String,
        timezone: String,
    },
    /// The pre-call checks found no deployment whose context window fits the prompt; `detail`
    /// names each one dropped for it.
    #[error("no deployment of `{model}` has a context window large enough for this call")]
    ContextWindowExceeded {
        model: String,
        detail: String,
        held_for_fallback: bool,
    },
    /// The pre-call checks found no deployment of `model` that takes the requested `params`.
    #[error("no deployment of `{model}` supports {params:?}")]
    UnsupportedParams { model: String, params: Vec<String> },
    /// The routing plugins left none of the healthy deployments' models.
    #[error("no deployments left after routing-plugin filtering: {models:?}")]
    RoutingPluginsLeftNothing { models: Vec<String> },
    /// The request's `_router_weights` failed `validate_router_weights` when simple-shuffle picked.
    #[error("the request's router weights are invalid")]
    InvalidRouterWeights,
    /// A deployment's `litellm_params` `metric` (weight, rpm or tpm) is not a number.
    #[error("deployment {metric} must be numeric")]
    NonNumericWeight { metric: &'static str },
    /// A router with routing plugins was asked for a pick on the sync path, which never runs them.
    #[error("routing plugins only run on the async selection path")]
    RoutingPluginsNeedAsync,
    /// The stale routing-group member map (`_model_to_group`, kept as it was when a raw
    /// `routing_groups` write replaced the groups) names a group that is no longer configured:
    /// Python's `_get_routing_context` raises `KeyError(group)` for every pick of the name.
    #[error("routing group `{group}` is no longer configured")]
    MissingRoutingGroup { group: String },
    /// The router's `default_deployment` is not a value Python can copy for `model`
    /// (`_try_early_resolve_deployments_for_model_not_in_names` raises the copy's error).
    #[error("the default deployment cannot be served for `{model}`")]
    DefaultDeploymentRaises { model: String },
    /// A written model-name or team index names a position past the end of the model list:
    /// Python's lookup of `model` raises `IndexError`.
    #[error("a written index of `{model}` names a position past the model list")]
    IndexOutOfRange { model: String },
    /// A model-info query raised where the Python router raises: `exception` names the Python
    /// exception class (`KeyError`, `TypeError`, `AttributeError`, `ValueError`) and `detail` its
    /// argument.
    #[error("the model-info query raised {exception}({detail:?})")]
    ModelInfo {
        exception: &'static str,
        detail: String,
    },
}

impl From<AttemptError> for Error {
    fn from(failure: AttemptError) -> Self {
        Self::Attempt {
            failure: Box::new(failure),
            raised_by: RaisedBy::Core,
        }
    }
}

impl Error {
    /// The refusal behind this error, when a pre-call check turned the picked deployment away.
    pub fn as_refused(&self) -> Option<&Refused> {
        match self {
            Self::Attempt {
                raised_by: RaisedBy::PreCallCheck(refused),
                ..
            } => Some(refused),
            _ => None,
        }
    }

    /// A callback filter turned the group's candidates away: the group is served, so the failure
    /// is the caller's answer and never a missing deployment.
    pub fn is_callback_filter_refusal(&self) -> bool {
        match self {
            Self::Attempt { raised_by, .. } => match raised_by {
                RaisedBy::CallbackFilter => true,
                RaisedBy::Host(_) | RaisedBy::PreCallCheck(_) | RaisedBy::Core => false,
            },
            Self::Config(_)
            | Self::Refused(_)
            | Self::UnknownModel { .. }
            | Self::NoHealthyDeployments { .. }
            | Self::Cache(_)
            | Self::Retired
            | Self::Paused { .. }
            | Self::NotPassThrough { .. }
            | Self::NoPassThroughDeployments { .. }
            | Self::OnlyMarkers { .. }
            | Self::EndpointNotSupported { .. }
            | Self::PtuReserved { .. }
            | Self::MultipleTeams { .. }
            | Self::MultipleModelGroups { .. }
            | Self::Reserved { .. }
            | Self::ContextWindowExceeded { .. }
            | Self::UnsupportedParams { .. }
            | Self::RoutingPluginsLeftNothing { .. }
            | Self::InvalidRouterWeights
            | Self::NonNumericWeight { .. }
            | Self::RoutingPluginsNeedAsync
            | Self::MissingRoutingGroup { .. }
            | Self::DefaultDeploymentRaises { .. }
            | Self::IndexOutOfRange { .. }
            | Self::ModelInfo { .. } => false,
        }
    }

    /// The failed attempt behind this error, when a deployment was called.
    pub fn attempt(&self) -> Option<&AttemptError> {
        match self {
            Self::Attempt { failure, .. } => Some(failure),
            Self::Config(_)
            | Self::Refused(_)
            | Self::UnknownModel { .. }
            | Self::NoHealthyDeployments { .. }
            | Self::Cache(_)
            | Self::Retired
            | Self::Paused { .. }
            | Self::NotPassThrough { .. }
            | Self::NoPassThroughDeployments { .. }
            | Self::OnlyMarkers { .. }
            | Self::EndpointNotSupported { .. }
            | Self::PtuReserved { .. }
            | Self::MultipleTeams { .. }
            | Self::MultipleModelGroups { .. }
            | Self::Reserved { .. }
            | Self::ContextWindowExceeded { .. }
            | Self::UnsupportedParams { .. }
            | Self::RoutingPluginsLeftNothing { .. }
            | Self::InvalidRouterWeights
            | Self::NonNumericWeight { .. }
            | Self::RoutingPluginsNeedAsync
            | Self::MissingRoutingGroup { .. }
            | Self::DefaultDeploymentRaises { .. }
            | Self::IndexOutOfRange { .. }
            | Self::ModelInfo { .. } => None,
        }
    }

    /// The Python exception a pick that failed with this error raises, as the retry loop
    /// decides by it (its class names, most specific first, and its status): `None` for an
    /// attempt's failure and for errors no pick raises.
    pub fn pick_failure(&self) -> Option<AttemptError> {
        const BAD_REQUEST: &[&str] = &["BadRequestError"];
        let (classes, status): (&[&str], Option<u16>) = match self {
            Self::UnknownModel { .. }
            | Self::OnlyMarkers { .. }
            | Self::PtuReserved { .. }
            | Self::NotPassThrough { .. }
            | Self::NoPassThroughDeployments { .. }
            | Self::MultipleTeams { .. }
            | Self::MultipleModelGroups { .. }
            | Self::Reserved { .. } => (BAD_REQUEST, Some(400)),
            Self::EndpointNotSupported { .. } => (
                &["EndpointNotSupportedByModelError", "BadRequestError"],
                Some(400),
            ),
            Self::ContextWindowExceeded { .. } => (
                &["ContextWindowExceededError", "BadRequestError"],
                Some(400),
            ),
            Self::UnsupportedParams { .. } => {
                (&["UnsupportedParamsError", "BadRequestError"], Some(400))
            }
            Self::Paused { .. } => (&["ServiceUnavailableError"], Some(503)),
            Self::NoHealthyDeployments { .. } => (&["RouterRateLimitError", "ValueError"], None),
            Self::RoutingPluginsLeftNothing { .. } | Self::RoutingPluginsNeedAsync => {
                (&["ValueError"], None)
            }
            Self::InvalidRouterWeights => (&["ValidationError", "ValueError"], None),
            Self::NonNumericWeight { .. } => (&["TypeError"], None),
            Self::MissingRoutingGroup { .. } => (&["KeyError", "LookupError"], None),
            Self::IndexOutOfRange { .. } => (&["IndexError", "LookupError"], None),
            Self::DefaultDeploymentRaises { .. } => (&["Exception"], None),
            Self::Attempt { .. }
            | Self::Refused(_)
            | Self::Config(_)
            | Self::Cache(_)
            | Self::Retired
            | Self::ModelInfo { .. } => return None,
        };
        let mut failure = AttemptError::host_raised(classes);
        failure.status = status;
        Some(failure)
    }

    /// A copy of a pick's error, for the events that name it; `None` for any other error.
    pub fn pick_copy(&self) -> Option<Self> {
        Some(match self {
            Self::UnknownModel { model } => Self::UnknownModel {
                model: model.clone(),
            },
            Self::NoHealthyDeployments { model, request_ids } => Self::NoHealthyDeployments {
                model: model.clone(),
                request_ids: request_ids.clone(),
            },
            Self::Paused { model } => Self::Paused {
                model: model.clone(),
            },
            Self::NotPassThrough { id } => Self::NotPassThrough { id: id.clone() },
            Self::NoPassThroughDeployments { model } => Self::NoPassThroughDeployments {
                model: model.clone(),
            },
            Self::OnlyMarkers { model } => Self::OnlyMarkers {
                model: model.clone(),
            },
            Self::EndpointNotSupported { model, message } => Self::EndpointNotSupported {
                model: model.clone(),
                message: message.clone(),
            },
            Self::PtuReserved { model } => Self::PtuReserved {
                model: model.clone(),
            },
            Self::MultipleTeams { model } => Self::MultipleTeams {
                model: model.clone(),
            },
            Self::MultipleModelGroups { model } => Self::MultipleModelGroups {
                model: model.clone(),
            },
            Self::Reserved {
                model,
                until,
                timezone,
            } => Self::Reserved {
                model: model.clone(),
                until: until.clone(),
                timezone: timezone.clone(),
            },
            Self::ContextWindowExceeded {
                model,
                detail,
                held_for_fallback,
            } => Self::ContextWindowExceeded {
                model: model.clone(),
                detail: detail.clone(),
                held_for_fallback: *held_for_fallback,
            },
            Self::UnsupportedParams { model, params } => Self::UnsupportedParams {
                model: model.clone(),
                params: params.clone(),
            },
            Self::RoutingPluginsLeftNothing { models } => Self::RoutingPluginsLeftNothing {
                models: models.clone(),
            },
            Self::InvalidRouterWeights => Self::InvalidRouterWeights,
            Self::NonNumericWeight { metric } => Self::NonNumericWeight { metric },
            Self::RoutingPluginsNeedAsync => Self::RoutingPluginsNeedAsync,
            Self::MissingRoutingGroup { group } => Self::MissingRoutingGroup {
                group: group.clone(),
            },
            Self::DefaultDeploymentRaises { model } => Self::DefaultDeploymentRaises {
                model: model.clone(),
            },
            Self::IndexOutOfRange { model } => Self::IndexOutOfRange {
                model: model.clone(),
            },
            Self::Attempt { .. }
            | Self::Refused(_)
            | Self::Config(_)
            | Self::Cache(_)
            | Self::Retired
            | Self::ModelInfo { .. } => return None,
        })
    }
}

/// The class of a failed attempt, as litellm's exception mapping names it.
#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    Hash,
    strum::Display,
    strum::EnumString,
    strum::IntoStaticStr,
    strum::VariantArray,
    serde_with::SerializeDisplay,
)]
pub enum FailureKind {
    #[strum(serialize = "RateLimitError")]
    RateLimit,
    #[strum(serialize = "ContextWindowExceededError")]
    ContextWindowExceeded,
    #[strum(serialize = "ContentPolicyViolationError")]
    ContentPolicyViolation,
    #[strum(serialize = "AuthenticationError")]
    Authentication,
    #[strum(serialize = "PermissionDeniedError")]
    PermissionDenied,
    #[strum(serialize = "NotFoundError")]
    NotFound,
    #[strum(serialize = "BadRequestError")]
    BadRequest,
    #[strum(serialize = "Timeout")]
    Timeout,
    #[strum(serialize = "APIConnectionError")]
    ApiConnection,
    #[strum(serialize = "InternalServerError")]
    InternalServer,
    #[strum(serialize = "ServiceUnavailableError")]
    ServiceUnavailable,
    #[strum(serialize = "BadGatewayError")]
    BadGateway,
    /// A guardrail blocked the request: never retried, never a fallback.
    #[strum(serialize = "GuardrailIntervention")]
    GuardrailIntervention,
    /// litellm rejected the request before calling the deployment (`MalformedRequestFieldError`,
    /// `UnsupportedEndpointError`, `DocumentFetchError`): never cools the deployment down.
    #[strum(serialize = "Declined")]
    Declined,
    /// The caller's own stored credential was rejected, not the deployment's
    /// (`CallerCredentialAuthenticationError`): never cools the deployment down.
    #[strum(serialize = "CallerCredentialAuthenticationError")]
    CallerCredentialAuthentication,
    /// A per-user credential exchange was rate limited (`CallerCredentialRateLimitError`): never
    /// cools the deployment down.
    #[strum(serialize = "CallerCredentialRateLimitError")]
    CallerCredentialRateLimit,
    /// The dynamic queue refused the attempt before the provider call (full, its wait ran out, or
    /// its coordination is unavailable): it ends the request with no retry, fallback or cooldown.
    #[strum(serialize = "QueueRejected")]
    QueueRejected,
    #[strum(serialize = "APIError")]
    Other,
}

impl FailureKind {
    /// The exception class litellm maps a provider's HTTP status to (`exception_type`). An
    /// overloaded provider's 529 is an `InternalServerError` there, not the
    /// `ServiceUnavailableError` a 503 is, and a retry policy names these classes.
    pub fn from_status(status: u16) -> Self {
        match status {
            400 | 422 => Self::BadRequest,
            401 => Self::Authentication,
            403 => Self::PermissionDenied,
            404 => Self::NotFound,
            408 | 504 => Self::Timeout,
            429 => Self::RateLimit,
            502 => Self::BadGateway,
            503 => Self::ServiceUnavailable,
            500..=599 => Self::InternalServer,
            _ => Self::Other,
        }
    }
}

/// Which of the call's host failures an error stands for: the slot the call keeps the host's own
/// error in, handed back in [`crate::CallError::raised`] when the call ends on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RaisedAt(pub(crate) usize);

/// Who made a failed attempt's error, which decides how the failure is recorded against the
/// deployment and what the host can say about it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RaisedBy {
    /// The host's attempt: the slot holds the host's own error, and the failure is recorded as
    /// `deployment_callback_on_failure` does.
    Host(RaisedAt),
    /// A pre-call check of the core, before any provider call
    /// (`async_routing_strategy_pre_call_checks`): the deployment cools down for the router's
    /// `cooldown_time` and nothing else is recorded.
    PreCallCheck(Box<Refused>),
    /// A deployment filter callback (`async_filter_deployments`) refused the group's candidates,
    /// before any deployment was picked.
    CallbackFilter,
    /// The core with no host error behind it, or a failure handed in from outside the call.
    Core,
}

/// What a pre-call check turned away.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refused {
    pub deployment_id: String,
    /// How long until the limit's window starts over, the `retry-after` the caller is told.
    pub resets_in: Duration,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FailedPod {
    pub id: Arc<str>,
    pub siblings: Arc<[String]>,
}

/// What the model itself cannot do on OpenRouter, whatever deployment of it is asked.
const OPENROUTER_MODEL_REFUSALS: [&str; 5] = [
    "No endpoints found that support tool use",
    "No endpoints found that support image input",
    "No endpoints found that support input audio",
    "No endpoints found that support input video",
    "No endpoints found that support the requested output modalities",
];

/// What a deployment's own settings, such as `provider.require_parameters`, or the account behind
/// its key can also cause, so each deployment answers for itself.
const OPENROUTER_SETTINGS_REFUSALS: [&str; 7] = [
    "No endpoints found that can handle the requested parameters",
    "No endpoints found that satisfy the max price",
    "No endpoints found for the request with quantization",
    "No endpoints found matching your data policy",
    "No allowed providers are available",
    "All providers have been ignored",
    "Every candidate endpoint was removed during routing",
];

/// One failed attempt, as typed facts the retry, fallback and cooldown rules decide by.
#[derive(Clone, Debug, thiserror::Error)]
#[error("the deployment call failed with {kind}")]
pub struct AttemptError {
    pub kind: FailureKind,
    pub status: Option<u16>,
    /// The provider's `retry-after` header (`_get_retry_after_from_exception_header`).
    pub retry_after: Option<Duration>,
    /// A deployment-level `num_retries` the failure carries (Python's `exception.num_retries`).
    pub num_retries: Option<u32>,
    /// The deployment the exception itself names (`_deployment_ids_to_skip_on_retry` reads its
    /// `retry_skip_deployment_id`, then `failed_deployment_id`): an exception raised again keeps
    /// the id its first failure stamped, whichever deployment raised it now.
    pub failed_deployment_id: Option<String>,
    /// The provider's error text, for the cooldown record Python writes (`exception_received`,
    /// masked past 50 characters) and for telling a LiteLLM proxy's model denial from a provider 404.
    pub detail: Option<Arc<str>>,
    /// The exception's class names, most specific first (its `__mro__`), for the rules Python
    /// decides by `isinstance`. Empty when the host reports none; the kind then stands in.
    pub classes: Box<[Arc<str>]>,
    /// The host already recorded what this failure does to the deployment's health (a routing
    /// pre-call check's failure, which Python's attempt handles itself: a rate limit cools the
    /// deployment down, anything else records nothing), or no failure callback runs for it (it
    /// was raised outside the litellm call, or a shared logging object already logged a failure),
    /// so the core records nothing.
    pub recorded: bool,
    /// The exception names its provider (`llm_provider` is set), which marks a provider's own
    /// bad request for `fallback_on_unsupported_params`.
    pub names_provider: bool,
    /// An agentic follow-up call failed after the first call was served
    /// (`is_agentic_followup_failure`): never retried, since a retry reruns every paid round. The
    /// failure keeps its own class, which decides its fallbacks and cooldown as for any failure.
    pub agentic_followup: bool,
    /// A file or batch create the provider may already hold (`is_create_that_may_already_exist`):
    /// neither retried nor sent to a fallback, since either sends the create again.
    pub create_may_exist: bool,
    /// One of `deployment_callback_on_failure`'s early exits holds: the failure says nothing about
    /// the deployment, so it is neither counted nor cooled down (a failed request still counts
    /// against the minute's requests, which `async_deployment_callback_on_failure` does apart).
    pub outside_deployment: bool,
    /// One of `_should_run_cooldown_logic`'s per-caller exits holds (`_is_per_user_provider_request`
    /// or a per-user Copilot deployment): the failure is counted but never cools the deployment.
    pub caller_scoped: bool,
    pub pod: Option<Arc<FailedPod>>,
    /// The exception has no `status_code` (Python's status `""`): `_is_cooldown_required` holds
    /// no cooldown for it, unlike a status the host could not read, which cools down as a 500.
    pub status_absent: bool,
    /// The failure counts against no per-minute requests: `async_deployment_callback_on_failure`
    /// does not run for a sync call, and returns at once for a batch retrieve.
    pub uncounted_request: bool,
    pub billed_response_tokens: u32,
}

impl AttemptError {
    pub fn new(kind: FailureKind, status: Option<u16>) -> Self {
        Self {
            kind,
            status,
            retry_after: None,
            num_retries: None,
            failed_deployment_id: None,
            detail: None,
            classes: Box::default(),
            recorded: false,
            names_provider: false,
            agentic_followup: false,
            create_may_exist: false,
            outside_deployment: false,
            caller_scoped: false,
            pod: None,
            status_absent: false,
            uncounted_request: false,
            billed_response_tokens: 0,
        }
    }

    /// A provider's own error answer, which says something about the deployment that gave it.
    pub fn from_provider(status: u16, detail: &str, retry_after: Option<Duration>) -> Self {
        Self {
            retry_after,
            detail: Some(detail.into()),
            names_provider: true,
            ..Self::new(FailureKind::from_status(status), Some(status))
        }
    }

    /// The exception's class names, most specific first: the host's, else the kind's.
    pub fn class_names(&self) -> Vec<&str> {
        if self.classes.is_empty() {
            return crate::retry::kind_classes(self.kind).to_vec();
        }
        self.classes.iter().map(AsRef::as_ref).collect()
    }

    /// `isinstance(error, <class named name>)`.
    pub fn is_a(&self, name: &str) -> bool {
        self.class_names().contains(&name)
    }

    /// A LiteLLM proxy's 404 for a model the caller may not use. It says nothing about the
    /// deployment, so the router handles it as the 403 that proxy answered before.
    pub fn is_proxy_model_access_denial(&self) -> bool {
        self.status == Some(404)
            && self
                .detail
                .as_deref()
                .is_some_and(litellm_standard_logging::is_proxy_model_access_denial)
    }

    /// OpenRouter has no provider of the model for what the request asks, which another deployment
    /// may serve. `is_unsupported_openrouter_request` in `cooldown_handlers.py` reads the same
    /// messages.
    pub fn is_unsupported_openrouter_request(&self) -> bool {
        self.openrouter_refused(&OPENROUTER_MODEL_REFUSALS)
            || self.openrouter_refused(&OPENROUTER_SETTINGS_REFUSALS)
    }

    /// OpenRouter has no provider of the model for what the caller sent, which the host found the
    /// caller asked for, so no other deployment of that model can serve it either.
    pub fn is_refused_by_the_openrouter_model(&self) -> bool {
        self.outside_deployment && self.openrouter_refused(&OPENROUTER_MODEL_REFUSALS)
    }

    fn openrouter_refused(&self, messages: &[&str]) -> bool {
        self.status == Some(404)
            && self
                .detail
                .as_deref()
                .is_some_and(|detail| messages.iter().any(|message| detail.contains(message)))
    }

    pub fn is_retried_refusal(&self) -> bool {
        self.is_a("UnsupportedEndpointError") || self.is_a("DocumentFetchError")
    }

    /// No retry can clear the failure: a guardrail block is the guardrail's answer to the caller,
    /// a failed agentic follow-up reruns every paid round, a
    /// request alone over every deployment's tpm limit (`RequestOverDeploymentTpmError`) stays
    /// over it, a follow-up whose earlier turns cannot be found stays unanswerable, a request
    /// invalid as sent stays invalid, a queue rejection ends the request, and an image request the
    /// provider answered without an image is not sent again, since the provider bills each answer.
    /// Its fallbacks still run, except a guardrail block's, a queue rejection's and those of a
    /// request invalid as sent.
    pub fn ends_retries(&self) -> bool {
        self.kind == FailureKind::GuardrailIntervention
            || self.agentic_followup
            || self.is_a("RequestOverDeploymentTpmError")
            || self.is_a("UnresolvablePreviousResponseError")
            || self.is_a("ImageRefusalError")
            || self.is_a("UnservedImageError")
            || self.invalid_as_sent()
            || self.queue_rejected()
    }

    /// The request itself is invalid as sent: no deployment can answer it, or it carries signed
    /// thinking from another conversation. A lenient deployment would answer what the error
    /// refused, so the level that raised it neither retries nor falls back.
    pub fn invalid_as_sent(&self) -> bool {
        self.invalid_on_every_deployment() || self.is_thinking_binding_mismatch()
    }

    /// A follow-up to a response no provider holds, or a Responses message without a role, which
    /// OpenAI's API refuses too: a fallback hop that raises it ends the whole call with it. A
    /// thinking binding mismatch is one deployment's verdict on a signature, so a hop that raises
    /// it only fails that hop and the next fallback still runs.
    pub fn invalid_on_every_deployment(&self) -> bool {
        self.is_a("UnknownPreviousResponseError") || self.is_a("MissingResponsesMessageRoleError")
    }

    /// Anthropic's 400 for a signed thinking block replayed under a different conversation
    /// (`is_anthropic_thinking_binding_mismatch_error`): the caller gets it back to repair the
    /// history, so a fallback must not answer the stale thinking on another group's spend.
    fn is_thinking_binding_mismatch(&self) -> bool {
        self.status == Some(400)
            && self.kind == FailureKind::BadRequest
            && self
                .detail
                .as_deref()
                .is_some_and(litellm_standard_logging::is_thinking_binding_mismatch)
    }

    /// The dynamic queue refused the attempt: the request ends with this error and runs no fallback.
    pub fn queue_rejected(&self) -> bool {
        self.kind == FailureKind::QueueRejected
    }

    #[must_use]
    pub fn with_retry_after(self, retry_after: Duration) -> Self {
        Self {
            retry_after: Some(retry_after),
            ..self
        }
    }

    /// A plain Python exception the host raised outside any attempt (a `KeyError` from a stale
    /// routing-group lookup, an error a retry policy lookup raised): no status, no provider,
    /// nothing recorded against a deployment. `classes` are its class names, most specific first.
    pub fn host_raised(classes: &[&str]) -> Self {
        Self {
            classes: classes.iter().map(|class| (*class).into()).collect(),
            recorded: true,
            ..Self::new(FailureKind::Other, None)
        }
    }

    /// The status Python's cooldown rules read: the provider's, else 500.
    pub fn cooldown_status(&self) -> u16 {
        self.status.unwrap_or(500)
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    const BINDING_MISMATCH: &str = "litellm.BadRequestError: AnthropicException - messages.1.content.0: Invalid `signature` in `thinking` block. The block is bound to a different conversation.";

    #[rstest]
    #[case::a_binding_mismatch(FailureKind::BadRequest, 400, Some(BINDING_MISMATCH), true)]
    #[case::another_bad_request(
        FailureKind::BadRequest,
        400,
        Some("messages.1.content.0: Invalid `signature` in `thinking` block"),
        false
    )]
    #[case::a_bad_request_echoing_the_phrase_from_a_tool_name(
        FailureKind::BadRequest,
        400,
        Some(
            "litellm.BadRequestError: AnthropicException - Tool 'bound to a different conversation' not found in provided tools"
        ),
        false
    )]
    #[case::a_bad_request_echoing_the_whole_sentence(
        FailureKind::BadRequest,
        400,
        Some(
            "litellm.BadRequestError: AnthropicException - thinking: Input tag 'messages.1.content.0: Invalid `signature` in `thinking` block. The block is bound to a different conversation.' found using 'type' does not match any of the expected tags"
        ),
        false
    )]
    #[case::a_bad_request_without_text(FailureKind::BadRequest, 400, None, false)]
    #[case::a_server_error_quoting_it(
        FailureKind::InternalServer,
        500,
        Some(BINDING_MISMATCH),
        false
    )]
    fn thinking_bound_to_another_conversation_is_invalid_as_sent(
        #[case] kind: FailureKind,
        #[case] status: u16,
        #[case] detail: Option<&str>,
        #[case] invalid: bool,
    ) {
        let mut failed = AttemptError::new(kind, Some(status));
        failed.detail = detail.map(Into::into);
        assert_eq!(
            (failed.invalid_as_sent(), failed.ends_retries()),
            (invalid, invalid)
        );
    }

    #[rstest]
    #[case::a_server_error(500, FailureKind::InternalServer)]
    #[case::a_bad_gateway(502, FailureKind::BadGateway)]
    #[case::an_unavailable_provider(503, FailureKind::ServiceUnavailable)]
    #[case::an_overloaded_provider(529, FailureKind::InternalServer)]
    fn a_5xx_status_is_the_class_litellm_raises_for_it(
        #[case] status: u16,
        #[case] class: FailureKind,
    ) {
        assert_eq!(FailureKind::from_status(status), class);
    }

    #[rstest]
    #[case::rate_limit("RateLimitError", FailureKind::RateLimit)]
    #[case::context_window("ContextWindowExceededError", FailureKind::ContextWindowExceeded)]
    #[case::caller_credential_auth(
        "CallerCredentialAuthenticationError",
        FailureKind::CallerCredentialAuthentication
    )]
    #[case::caller_credential_rate_limit(
        "CallerCredentialRateLimitError",
        FailureKind::CallerCredentialRateLimit
    )]
    #[case::other("APIError", FailureKind::Other)]
    fn failure_kind_round_trips_its_exception_name(#[case] wire: &str, #[case] kind: FailureKind) {
        assert_eq!(wire.parse::<FailureKind>().unwrap(), kind);
        assert_eq!(<&'static str>::from(kind), wire);
    }

    #[rstest]
    #[case::rate_limit(FailureKind::RateLimit, "RateLimitError")]
    #[case::timeout(FailureKind::Timeout, "Timeout")]
    #[case::api_connection(FailureKind::ApiConnection, "APIConnectionError")]
    fn failure_kind_serializes_as_its_exception_name(
        #[case] kind: FailureKind,
        #[case] wire: &str,
    ) {
        assert_eq!(serde_json::to_value(kind).unwrap(), serde_json::json!(wire));
    }

    #[rstest]
    #[case::empty("")]
    #[case::lowercase("ratelimiterror")]
    fn failure_kind_rejects_unknown_names(#[case] wire: &str) {
        assert!(wire.parse::<FailureKind>().is_err());
    }
}
