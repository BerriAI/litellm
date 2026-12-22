//! A failed Decisions call as the proxy answers the litellm exception Python raises for it:
//! `_map_upstream_exception` in `litellm/decisions/call.py`, then `handle_llm_api_exception`.

use std::sync::LazyLock;

use axum::http::StatusCode;
use litellm_core_utils::exception_mapping_utils::{
    ExceptionContext, ExceptionFamily, OriginalException, PublicError, body_error_code,
    exception_type, is_context_window_exceeded, tells_of_a_timeout,
};
use litellm_inference::Error as InferenceError;
use litellm_llms::{Error as LlmError, ErrorDetail, base_llm::decisions::error::DecisionsRefusal};
use litellm_python_compat::json::{dumps, from_json};
use litellm_redaction::SecretRedactor;
use litellm_router_core::FailureKind;
use litellm_standard_logging::ExceptionClass;
use regex::Regex;
use serde_json::{Map, Value, json};

use crate::{
    Error,
    error::openai_error_type,
    record::{CallFailure, exception_class},
};

const MINIMUM_CUSTOM_KEY_LENGTH: usize = 16;
const REDACTED: &str = "REDACTED";
const CONTEXT_LENGTH_EXCEEDED: &str = "context_length_exceeded";
const CYBER_POLICY: &str = "cyber_policy";
const RATE_LIMIT_TYPE: &str = "throttling_error";
/// `RouterErrorTypes.all_deployments_in_cooldown`
const ALL_COOLING_TYPE: &str = "all_deployments_in_cooldown";
const SERVER_FAULTS: [&str; 3] = [
    "Web server is returning an unknown error",
    "The server had an error processing your request.",
    "Mistral API raised a streaming error",
];
const AZURE_SERVER_FAULT: &str = "Internal server error";
const AZURE_CONTENT_POLICY: [&str; 7] = [
    "content_policy_violation",
    "responsibleaipolicyviolation",
    "the response was filtered due to the prompt triggering azure openai's content management",
    "your task failed as a result of our safety system",
    "the model produced invalid content",
    "content_filter_policy",
    "your request was rejected as a result of our safety system",
];
const VERTEX_PROJECT: [&str; 2] = [
    "Vertex AI API has not been used in project",
    "Unable to find your project",
];
const VERTEX_PAYLOAD: [&str; 1] = ["400 Request payload size exceeds"];
const VERTEX_QUOTA: [&str; 4] = [
    "429 Quota exceeded",
    "Quota exceeded for",
    "Resource exhausted",
    "429 Unable to submit request because the service is temporarily out of capacity.",
];
const VERTEX_FAULTS: [&str; 4] = [
    "None Unknown Error.",
    "Content has no parts.",
    "500 Internal Server Error",
    "The model is overloaded.",
];
const OPENAI_ERROR_FIELDS: [&str; 6] = [
    "object",
    "message",
    "type",
    "param",
    "code",
    "provider_specific_fields",
];

static REDACTOR: LazyLock<SecretRedactor> =
    LazyLock::new(|| SecretRedactor::new(MINIMUM_CUSTOM_KEY_LENGTH));

static PROXIED_CLASS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"litellm\.(\w+Error)").expect("a valid pattern"));

static STANDALONE_403: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:^|[^0-9A-Za-z])403(?:[^0-9A-Za-z]|$)").expect("a valid pattern")
});

/// The status and the `error` object a client reads.
#[derive(Debug, PartialEq)]
pub(crate) struct DecisionsFailure {
    pub(crate) status: StatusCode,
    class: Option<ExceptionClass>,
    message: String,
    kind: String,
    param: Option<String>,
    overflows_context: bool,
    provider_specific_fields: Map<String, Value>,
}

fn tells_of_a_403(body: &str) -> bool {
    matches!(body_error_code(body), None | Some(403)) && STANDALONE_403.is_match(body)
}

impl DecisionsFailure {
    /// The kind and status of an error answer the router picks its fallbacks by the exception
    /// class of, `None` for one whose status tells it enough.
    pub(crate) fn fallback_kind(
        upstream: u16,
        body: &str,
        provider: &str,
    ) -> Option<(FailureKind, u16)> {
        let answered = Self::answered(upstream, body, provider);
        let kind = match answered.class? {
            ExceptionClass::ContextWindowExceeded => FailureKind::ContextWindowExceeded,
            ExceptionClass::ContentPolicyViolation => FailureKind::ContentPolicyViolation,
            _ => return None,
        };
        Some((kind, answered.status.as_u16()))
    }

    /// `provider` is the provider of the deployment whose attempt raised `error`, and `failure` is
    /// `error` read as the exception the call's log names. `None` for a refusal, which names its
    /// own type, code and headers.
    pub(crate) fn of(error: &Error, provider: Option<&str>, failure: &CallFailure) -> Option<Self> {
        let status = error.status().as_u16();
        match error {
            Error::Refused(_) => None,
            Error::Route(route) => Some(Self::of_route(
                route,
                status,
                provider.unwrap_or_default(),
                failure,
            )),
            Error::NoDeployments(refused) if refused.all_cooling => Some(Self {
                kind: ALL_COOLING_TYPE.to_owned(),
                ..Self::raised(status, &error.message())
            }),
            error => Some(Self::raised(status, &error.message())),
        }
    }

    fn of_route(
        route: &InferenceError,
        status: u16,
        provider: &str,
        failure: &CallFailure,
    ) -> Self {
        if let Some((status, body)) = route.upstream_response() {
            return Self::answered(status, body, provider);
        }
        match (route, failure) {
            (InferenceError::Auth(litellm_auth::Error::MissingApiKey { provider, .. }), _) => {
                let message = format!("Missing API key for Decisions provider '{provider}'");
                Self::raised_as(ExceptionClass::Authentication, status, &message)
            }
            (InferenceError::Llm(LlmError::InvalidRequest(ErrorDetail::Decisions(refusal))), _) => {
                Self::raised_as(refused_as(refusal), status, &refusal.to_string())
            }
            (InferenceError::Llm(LlmError::InvalidResponse(detail)), _) => {
                let message = format!("{} - {detail}", label(provider));
                Self::raised_as(ExceptionClass::InternalServer, 500, &message)
            }
            (_, CallFailure::Raised { exception, .. }) => {
                let label = match route.timeout() {
                    Some(_) => String::new(),
                    None => format!("{} - ", label(provider)),
                };
                let message = exception
                    .message
                    .replacen(&mapped_label(provider), &label, 1);
                Self::raised(status, &message)
            }
            (_, CallFailure::ClientDisconnected) => {
                Self::raised(status, &litellm_error::Report::new(route).to_string())
            }
        }
    }

    pub(crate) fn body(&self) -> Value {
        let code = match self.overflows_context {
            true => CONTEXT_LENGTH_EXCEEDED,
            false => self.status.as_str(),
        };
        let mut error = json!({
            "message": self.message,
            "type": self.kind,
            "param": self.param,
            "code": code,
        });
        if !self.provider_specific_fields.is_empty() {
            error["provider_specific_fields"] =
                Value::Object(self.provider_specific_fields.clone());
        }
        json!({ "error": error })
    }

    fn raised(status: u16, message: &str) -> Self {
        Self {
            status: StatusCode::from_u16(answerable(status)).unwrap_or(StatusCode::BAD_GATEWAY),
            class: None,
            message: redacted(message),
            kind: openai_error_type(answerable(status)).to_owned(),
            param: None,
            overflows_context: false,
            provider_specific_fields: Map::new(),
        }
    }

    fn raised_as(class: ExceptionClass, status: u16, message: &str) -> Self {
        Self {
            class: Some(class),
            overflows_context: class == ExceptionClass::ContextWindowExceeded,
            ..Self::raised(status, &class.message(message))
        }
    }

    /// The provider answered with status `upstream` and `body`.
    fn answered(upstream: u16, body: &str, provider: &str) -> Self {
        let context = ExceptionContext {
            custom_llm_provider: provider.to_owned(),
            ..ExceptionContext::default()
        };
        let original = OriginalException::Http {
            status: upstream,
            body: body.to_owned(),
            headers: Vec::new(),
        };
        let failure = exception_type(&context, None, &original);
        let mapped = failure.error;
        let told = format!("{}{body}", mapped_label(provider));
        let hint = failure.message.strip_prefix(&told).unwrap_or_default();
        let status = match mapped {
            PublicError::RateLimit
            | PublicError::InternalServer
            | PublicError::Timeout { .. }
            | PublicError::Api { .. } => mapped.status_code(),
            _ => upstream,
        };
        let carried = openai_error(body).unwrap_or_default();
        let raised = match (provider, ExceptionFamily::for_provider(provider)) {
            _ if tells_of_a_timeout(body) => {
                let message = format!("APITimeoutError - Request timed out. Error_str: {body}");
                Self::raised_as(ExceptionClass::Timeout, 408, &message)
            }
            ("litellm_proxy", _) if let Some(class) = proxied_class(body) => {
                Self::raised_as(class, proxied_status(class, status), body)
            }
            ("azure", _) => return Self::azure(status, body, carried),
            ("openrouter", _) => Self::openrouter(status, body, &carried),
            (_, ExceptionFamily::OpenAiCompatible)
                if carried.get("code").is_some_and(|code| code == CYBER_POLICY) =>
            {
                Self::cyber_policy(upstream, body, provider, &carried)
            }
            (_, ExceptionFamily::OpenAiCompatible) => {
                Self::openai_compatible(status, body, provider, mapped, hint, &carried)
            }
            (_, ExceptionFamily::VertexAi) => Self::vertex(upstream, body, provider, mapped),
            ("databricks", _) if is_context_window_exceeded(body) => {
                let message = format!("DatabricksException: Context Window Error - {body}");
                Self::raised_as(ExceptionClass::ContextWindowExceeded, status, &message)
            }
            _ => {
                let status = match (provider, status) {
                    ("databricks", 422) => 400,
                    (_, status) => answerable(status),
                };
                Self::raised_as(exception_class(mapped), status, &told)
            }
        };
        Self {
            kind: match raised.class {
                Some(ExceptionClass::RateLimit) => RATE_LIMIT_TYPE.to_owned(),
                _ => raised.kind,
            },
            param: carried.get("param").and_then(Value::as_str).map(redacted),
            provider_specific_fields: provider_specific_fields(carried),
            ..raised
        }
    }

    /// The first branch of `_map_openai_exception`, whose message is the whole body.
    fn cyber_policy(status: u16, body: &str, provider: &str, carried: &Map<String, Value>) -> Self {
        let message = format!("ContentPolicyViolationError: {} - {body}", label(provider));
        Self::raised_as(ExceptionClass::ContentPolicyViolation, status, &message)
            .with_the_providers_type(carried)
    }

    fn with_the_providers_type(self, carried: &Map<String, Value>) -> Self {
        let kind = carried
            .get("type")
            .and_then(Value::as_str)
            .filter(|kind| is_error_kind(kind));
        Self {
            kind: kind.map_or(self.kind, str::to_owned),
            ..self
        }
    }

    /// `_map_openai_exception`: the message is the provider's own, most branches name the class a
    /// second time, and the ones that pass the provider's `body` on keep its `type` and `code`.
    fn openai_compatible(
        status: u16,
        body: &str,
        provider: &str,
        mapped: PublicError,
        hint: &str,
        carried: &Map<String, Value>,
    ) -> Self {
        let rejected =
            body.contains("invalid_request_error") && !body.contains("Incorrect API key provided");
        let class = match (mapped, status) {
            (PublicError::BadRequest, 400 | 422) => ExceptionClass::BadRequest,
            (PublicError::BadRequest, _) if !rejected && hint.is_empty() => ExceptionClass::Api,
            (PublicError::ApiConnection, _) => ExceptionClass::Api,
            _ => exception_class(mapped),
        };
        let second_name = match class {
            ExceptionClass::BadRequest | ExceptionClass::PermissionDenied => String::new(),
            ExceptionClass::Authentication | ExceptionClass::NotFound if rejected => String::new(),
            ExceptionClass::InternalServer | ExceptionClass::Api
                if SERVER_FAULTS.iter().any(|fault| body.contains(fault)) =>
            {
                String::new()
            }
            ExceptionClass::Timeout if body.contains("A timeout occurred") => String::new(),
            ExceptionClass::Timeout => "Timeout Error: ".to_owned(),
            class => format!("{}: ", <&str>::from(class)),
        };
        let text = |name: &str| carried.get(name).and_then(Value::as_str);
        let message = format!(
            "{second_name}{}{}{hint}",
            mapped_label(provider),
            text("message").unwrap_or(body)
        );
        let raised = Self::raised_as(class, status, &message);
        let carries_body = match class {
            ExceptionClass::ContextWindowExceeded
            | ExceptionClass::RateLimit
            | ExceptionClass::Timeout => false,
            ExceptionClass::BadRequest
            | ExceptionClass::ContentPolicyViolation
            | ExceptionClass::InternalServer => true,
            ExceptionClass::NotFound => rejected && status == 404,
            _ => rejected,
        };
        if !carries_body {
            return raised;
        }
        Self {
            overflows_context: text("code") == Some(CONTEXT_LENGTH_EXCEEDED),
            ..match class {
                ExceptionClass::InternalServer => raised,
                _ => raised.with_the_providers_type(carried),
            }
        }
    }

    /// `_map_vertex_exception`, which Gemini shares.
    fn vertex(upstream: u16, body: &str, provider: &str, mapped: PublicError) -> Self {
        let name = label(provider);
        let class = exception_class(mapped);
        let tells = |texts: &[&str]| texts.iter().any(|text| body.contains(text));
        let named = |class: &str| format!("litellm.{class}: {provider}Exception");
        let (status, class, label) = match (mapped, upstream) {
            (PublicError::BadRequest, _) if tells(&VERTEX_PROJECT) => {
                (400, class, named("BadRequestError"))
            }
            (PublicError::ContextWindowExceeded, _) if tells(&VERTEX_PAYLOAD) => (400, class, name),
            (PublicError::ContextWindowExceeded, _) => {
                (400, class, format!("ContextWindowExceededError: {name}"))
            }
            (PublicError::Authentication, _) => (401, class, name),
            (PublicError::ContentPolicyViolation, _) => {
                (400, class, format!("{name} ContentPolicyViolationError"))
            }
            (PublicError::PermissionDenied | PublicError::InternalServer, 403 | 500)
                if tells_of_a_403(body) =>
            {
                let label = format!("{name} BadRequestError");
                (403, ExceptionClass::BadRequest, label)
            }
            (PublicError::BadGateway, _) => (500, ExceptionClass::ApiConnection, name),
            (PublicError::RateLimit, _) if upstream != 429 || tells(&VERTEX_QUOTA) => {
                (429, class, named("RateLimitError"))
            }
            (PublicError::RateLimit, _) => (429, class, format!("litellm.RateLimitError: {name}")),
            (PublicError::BadRequest, 400) => (400, class, format!("{name} BadRequestError")),
            (PublicError::InternalServer, _) if tells(&VERTEX_FAULTS) => {
                (500, class, named("InternalServerError"))
            }
            (PublicError::InternalServer, _) => (500, class, format!("{name} InternalServerError")),
            _ => (answerable(upstream), class, name),
        };
        Self::raised_as(class, status, &format!("{label} - {body}"))
    }

    /// `_map_azure_exception`.
    fn azure(status: u16, body: &str, carried: Map<String, Value>) -> Self {
        let faulted = body.contains(AZURE_SERVER_FAULT);
        let lowered = body.to_lowercase();
        if !faulted
            && AZURE_CONTENT_POLICY
                .iter()
                .any(|text| lowered.contains(text))
        {
            return Self {
                kind: "invalid_request_error".to_owned(),
                provider_specific_fields: Map::from_iter([
                    ("code".to_owned(), json!("content_policy_violation")),
                    ("innererror".to_owned(), Value::Null),
                    ("inner_error".to_owned(), Value::Null),
                    ("azure_error".to_owned(), Value::Null),
                ]),
                ..Self::raised_as(ExceptionClass::ContentPolicyViolation, status, body)
            };
        }
        let (class, status) = match status {
            _ if faulted => (ExceptionClass::InternalServer, 500),
            400 if is_context_window_exceeded(body) => {
                (ExceptionClass::ContextWindowExceeded, status)
            }
            502 => (ExceptionClass::BadGateway, status),
            status => (class_of_status(status), status),
        };
        let name = match (class, status) {
            _ if faulted => format!("{AZURE_SERVER_FAULT} "),
            (ExceptionClass::BadRequest, 400) if !body.contains("invalid_request_error") => {
                String::new()
            }
            (class, _) => format!("{} ", <&str>::from(class)),
        };
        let raised = Self::raised_as(class, status, &format!("AzureException {name}- {body}"));
        Self {
            kind: match class {
                ExceptionClass::RateLimit => RATE_LIMIT_TYPE.to_owned(),
                _ => raised.kind,
            },
            param: carried.get("param").and_then(Value::as_str).map(redacted),
            provider_specific_fields: provider_specific_fields(carried),
            ..raised
        }
    }

    /// `_map_openrouter_exception`: the class follows the status alone, and OpenRouter's own
    /// upstream error is appended to its message.
    fn openrouter(status: u16, body: &str, carried: &Map<String, Value>) -> Self {
        let class = class_of_status(status);
        let second_name = match (class, status) {
            (_, 400) => String::new(),
            (ExceptionClass::Timeout, _) => "Timeout Error: ".to_owned(),
            (class, _) => format!("{}: ", <&str>::from(class)),
        };
        let text = |name: &str| carried.get(name).and_then(Value::as_str);
        let told = text("message").unwrap_or(body);
        let reason = carried
            .get("metadata")
            .and_then(|metadata| metadata.get("raw"))
            .and_then(upstream_reason)
            .filter(|reason| reason != told)
            .map(|reason| format!(" - {reason}"))
            .unwrap_or_default();
        let message = format!("{second_name}OpenrouterException - {told}{reason}");
        let raised = Self::raised_as(class, status, &message);
        let keeps_type = !matches!(
            class,
            ExceptionClass::Timeout | ExceptionClass::ServiceUnavailable
        );
        if keeps_type {
            raised.with_the_providers_type(carried)
        } else {
            raised
        }
    }
}

/// The class Azure's and OpenRouter's own mappers raise for a status.
fn class_of_status(status: u16) -> ExceptionClass {
    match status {
        400 | 422 => ExceptionClass::BadRequest,
        401 => ExceptionClass::Authentication,
        404 => ExceptionClass::NotFound,
        408 | 504 => ExceptionClass::Timeout,
        429 => ExceptionClass::RateLimit,
        503 => ExceptionClass::ServiceUnavailable,
        _ => ExceptionClass::Api,
    }
}

/// `extract_and_raise_litellm_exception`: the class the text of a LiteLLM proxy's error names.
fn proxied_class(body: &str) -> Option<ExceptionClass> {
    match PROXIED_CLASS.captures(body)?[1].parse().ok()? {
        ExceptionClass::Api => Some(ExceptionClass::ApiConnection),
        class => Some(class),
    }
}

fn proxied_status(class: ExceptionClass, status: u16) -> u16 {
    match class {
        ExceptionClass::RateLimit => 429,
        ExceptionClass::ServiceUnavailable => 503,
        ExceptionClass::BadGateway => 502,
        ExceptionClass::InternalServer | ExceptionClass::ApiConnection => 500,
        _ => status,
    }
}

/// The status a client reads: the proxy cannot answer an error with a success or a redirect.
fn answerable(status: u16) -> u16 {
    if status < 400 { 500 } else { status }
}

fn refused_as(refusal: &DecisionsRefusal) -> ExceptionClass {
    match refusal {
        DecisionsRefusal::UnsupportedParams { .. } => ExceptionClass::UnsupportedParams,
        _ => ExceptionClass::BadRequest,
    }
}

/// The name `_map_upstream_exception` gives a provider, `OpenaiException` for OpenAI.
fn label(provider: &str) -> String {
    let mut characters = provider.chars();
    match characters.next() {
        Some(first) => format!("{}{}Exception", first.to_uppercase(), characters.as_str()),
        None => "Exception".to_owned(),
    }
}

/// The start `exception_type` gives a provider's message, `OpenAIException - ` for OpenAI.
fn mapped_label(provider: &str) -> String {
    match provider {
        "openai" => "OpenAIException - ".to_owned(),
        provider => format!("{} - ", label(provider)),
    }
}

/// `_decoded_openai_error`: the error object of an OpenAI error body.
fn openai_error(body: &str) -> Option<Map<String, Value>> {
    let Ok(Value::Object(mut body)) = serde_json::from_str(body) else {
        return None;
    };
    let is_error = |body: &Map<String, Value>, key| body.get(key).is_some_and(|v| v == "error");
    if is_error(&body, "type") {
        return None;
    }
    let error = match body.remove("error") {
        Some(Value::Object(error)) => error,
        _ if is_error(&body, "object") => body,
        _ => return None,
    };
    error
        .get("message")
        .is_some_and(Value::is_string)
        .then_some(error)
}

/// `_openrouter_upstream_reason`: what the provider behind OpenRouter said.
fn upstream_reason(raw: &Value) -> Option<String> {
    match raw {
        Value::Null => None,
        Value::String(raw) if raw.is_empty() => None,
        Value::String(raw) => Some(
            openai_error(raw)
                .and_then(|error| error.get("message")?.as_str().map(str::to_owned))
                .unwrap_or_else(|| raw.clone()),
        ),
        raw => dumps(&from_json(raw.clone())).ok(),
    }
}

/// `relayed_provider_specific_fields`: what the provider's error holds beyond OpenAI's own fields.
fn provider_specific_fields(mut error: Map<String, Value>) -> Map<String, Value> {
    if let Some(Value::Object(declared)) = error.remove("provider_specific_fields") {
        return redacted_fields(declared);
    }
    redacted_fields(
        error
            .into_iter()
            .filter(|(name, value)| match name.as_str() {
                "code" => !value.is_null() && value != "" && !is_http_error(value),
                name => !OPENAI_ERROR_FIELDS.contains(&name),
            })
            .collect(),
    )
}

fn redacted_fields(fields: Map<String, Value>) -> Map<String, Value> {
    serde_json::from_str(&redacted(&Value::Object(fields).to_string())).unwrap_or_default()
}

fn is_http_error(code: &Value) -> bool {
    let code = match code {
        Value::String(code) => code.trim().parse().ok(),
        code => code.as_u64(),
    };
    code.is_some_and(|code| (400..600).contains(&code))
}

fn is_error_kind(kind: &str) -> bool {
    kind.starts_with(|first: char| first.is_ascii_lowercase())
        && kind
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

fn redacted(text: &str) -> String {
    REDACTOR
        .try_redact_internal(text)
        .unwrap_or_else(|_| REDACTED.to_owned())
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::{
        error::{Ended, ErrorFormat, NoDeployments},
        hooks::Refusal,
    };

    const LONG_PROMPT: &str = r#"{"error":{"message":"This model's maximum context length is 10","type":"invalid_request_error","param":"input","code":"context_length_exceeded"}}"#;

    fn answer(error: Error, provider: &str) -> (u16, Value) {
        let failure = CallFailure::from_error(&error, Some(provider), Some(TIMEOUT));
        let answer = DecisionsFailure::of(&error, Some(provider), &failure).unwrap();
        (answer.status.as_u16(), answer.body()["error"].take())
    }

    const TIMEOUT: std::time::Duration = std::time::Duration::from_secs(1);

    #[rstest]
    #[case::openrouter_naming_the_providers_own_message(
        "openrouter",
        500,
        r#"{"error":{"message":"bad thing","type":"invalid_request_error","param":"input","code":"some_code"}}"#,
        500,
        json!({"message": "litellm.APIError: APIError: OpenrouterException - bad thing", "type": "invalid_request_error", "param": "input", "code": "500", "provider_specific_fields": {"code": "some_code"}})
    )]
    #[case::openrouter_rejecting_a_request(
        "openrouter",
        400,
        r#"{"error":{"message":"bad thing","type":"invalid_request_error","param":"input","code":"some_code"}}"#,
        400,
        json!({"message": "litellm.BadRequestError: OpenrouterException - bad thing", "type": "invalid_request_error", "param": "input", "code": "400", "provider_specific_fields": {"code": "some_code"}})
    )]
    #[case::openrouter_relaying_its_own_providers_error(
        "openrouter",
        400,
        r#"{"error": {"message": "Provider returned error", "code": 400, "metadata": {"raw": "{\"error\": {\"message\": \"inner boom\", \"type\": \"x\"}}", "provider_name": "P"}}}"#,
        400,
        json!({"message": "litellm.BadRequestError: OpenrouterException - Provider returned error - inner boom", "type": "invalid_request_error", "param": null, "code": "400", "provider_specific_fields": {"metadata": {"raw": r#"{"error": {"message": "inner boom", "type": "x"}}"#, "provider_name": "P"}}})
    )]
    #[case::openrouter_relaying_an_error_object(
        "openrouter",
        502,
        r#"{"error": {"message": "Provider returned error", "code": 400, "metadata": {"raw": {"a": 1}}}}"#,
        502,
        json!({"message": r#"litellm.APIError: APIError: OpenrouterException - Provider returned error - {"a": 1}"#, "type": "internal_server_error", "param": null, "code": "502", "provider_specific_fields": {"metadata": {"raw": {"a": 1}}}})
    )]
    #[case::openrouter_timing_out(
        "openrouter",
        504,
        r#"{"error":{"message":"bad thing","type":"invalid_request_error","param":"input","code":"some_code"}}"#,
        504,
        json!({"message": "litellm.Timeout: Timeout Error: OpenrouterException - bad thing", "type": "internal_server_error", "param": "input", "code": "504", "provider_specific_fields": {"code": "some_code"}})
    )]
    #[case::azure_rejecting_a_key(
        "azure",
        401,
        "bad gateway",
        401,
        json!({"message": "litellm.AuthenticationError: AzureException AuthenticationError - bad gateway", "type": "authentication_error", "param": null, "code": "401"})
    )]
    #[case::azure_forbidding_a_request(
        "azure",
        403,
        r#"{"error":{"message":"bad thing","type":"invalid_request_error","param":"input","code":"some_code"}}"#,
        403,
        json!({"message": r#"litellm.APIError: AzureException APIError - {"error":{"message":"bad thing","type":"invalid_request_error","param":"input","code":"some_code"}}"#, "type": "permission_error", "param": "input", "code": "403", "provider_specific_fields": {"code": "some_code"}})
    )]
    #[case::azure_rejecting_plain_text(
        "azure",
        400,
        "bad gateway",
        400,
        json!({"message": "litellm.BadRequestError: AzureException - bad gateway", "type": "invalid_request_error", "param": null, "code": "400"})
    )]
    #[case::azure_reading_a_long_prompt(
        "azure",
        400,
        r#"{"error":{"message":"This model's maximum context length is 10","type":"invalid_request_error","param":"input","code":"context_length_exceeded"}}"#,
        400,
        json!({"message": r#"litellm.ContextWindowExceededError: litellm.BadRequestError: AzureException ContextWindowExceededError - {"error":{"message":"This model's maximum context length is 10","type":"invalid_request_error","param":"input","code":"context_length_exceeded"}}"#, "type": "invalid_request_error", "param": "input", "code": "context_length_exceeded", "provider_specific_fields": {"code": "context_length_exceeded"}})
    )]
    #[case::azure_filtering_content(
        "azure",
        400,
        r#"{"error": {"message": "The response was filtered due to the prompt triggering Azure OpenAI's content management policy.", "type": null, "param": "prompt", "code": "content_filter", "innererror": {"code": "ResponsibleAIPolicyViolation"}}}"#,
        400,
        json!({"message": r#"litellm.BadRequestError: litellm.ContentPolicyViolationError: {"error": {"message": "The response was filtered due to the prompt triggering Azure OpenAI's content management policy.", "type": null, "param": "prompt", "code": "content_filter", "innererror": {"code": "ResponsibleAIPolicyViolation"}}}"#, "type": "invalid_request_error", "param": null, "code": "400", "provider_specific_fields": {"code": "content_policy_violation", "innererror": null, "inner_error": null, "azure_error": null}})
    )]
    #[case::azure_behind_a_bad_gateway(
        "azure",
        502,
        "bad gateway",
        502,
        json!({"message": "litellm.BadGatewayError: AzureException BadGatewayError - bad gateway", "type": "internal_server_error", "param": null, "code": "502"})
    )]
    #[case::a_timeout_told_in_the_text(
        "openai",
        500,
        r#"{"error":{"message":"Request timed out.","type":"server_error","param":null,"code":null}}"#,
        408,
        json!({"message": r#"litellm.Timeout: APITimeoutError - Request timed out. Error_str: {"error":{"message":"Request timed out.","type":"server_error","param":null,"code":null}}"#, "type": "invalid_request_error", "param": null, "code": "408"})
    )]
    #[case::a_proxys_unavailable_provider(
        "litellm_proxy",
        400,
        r#"{"error":{"message":"litellm.ServiceUnavailableError: x","type":"internal_server_error","param":null,"code":"503"}}"#,
        503,
        json!({"message": r#"litellm.ServiceUnavailableError: {"error":{"message":"litellm.ServiceUnavailableError: x","type":"internal_server_error","param":null,"code":"503"}}"#, "type": "internal_server_error", "param": null, "code": "503"})
    )]
    #[case::a_proxys_rejected_request(
        "litellm_proxy",
        400,
        r#"{"error":{"message":"litellm.BadRequestError: OpenAIException - bad","type":"invalid_request_error","param":null,"code":"400"}}"#,
        400,
        json!({"message": r#"litellm.BadRequestError: {"error":{"message":"litellm.BadRequestError: OpenAIException - bad","type":"invalid_request_error","param":null,"code":"400"}}"#, "type": "invalid_request_error", "param": null, "code": "400"})
    )]
    #[case::a_redirect(
        "openai",
        302,
        "bad gateway",
        500,
        json!({"message": "litellm.APIError: APIError: OpenAIException - bad gateway", "type": "internal_server_error", "param": null, "code": "500"})
    )]
    #[case::a_redirect_from_a_provider_with_no_mapper(
        "typesafe",
        302,
        "bad gateway",
        500,
        json!({"message": "litellm.APIConnectionError: TypesafeException - bad gateway", "type": "internal_server_error", "param": null, "code": "500"})
    )]
    #[case::gemini_rejecting_a_request(
        "gemini",
        400,
        "bad gateway",
        400,
        json!({"message": "litellm.BadRequestError: GeminiException BadRequestError - bad gateway", "type": "invalid_request_error", "param": null, "code": "400"})
    )]
    #[case::gemini_limiting_the_rate(
        "gemini",
        429,
        "bad gateway",
        429,
        json!({"message": "litellm.RateLimitError: litellm.RateLimitError: GeminiException - bad gateway", "type": "throttling_error", "param": null, "code": "429"})
    )]
    #[case::vertex_failing(
        "vertex_ai",
        500,
        "bad gateway",
        500,
        json!({"message": "litellm.InternalServerError: Vertex_aiException InternalServerError - bad gateway", "type": "internal_server_error", "param": null, "code": "500"})
    )]
    #[case::gemini_behind_a_bad_gateway(
        "gemini",
        502,
        "bad gateway",
        500,
        json!({"message": "litellm.APIConnectionError: GeminiException - bad gateway", "type": "internal_server_error", "param": null, "code": "500"})
    )]
    #[case::a_vertex_project_with_no_api(
        "vertex_ai",
        403,
        "Vertex AI API has not been used in project x",
        400,
        json!({"message": "litellm.BadRequestError: litellm.BadRequestError: vertex_aiException - Vertex AI API has not been used in project x", "type": "invalid_request_error", "param": null, "code": "400"})
    )]
    #[case::gemini_refusing_the_payload(
        "gemini",
        400,
        "400 Request payload size exceeds the limit",
        400,
        json!({"message": "litellm.ContextWindowExceededError: litellm.BadRequestError: GeminiException - 400 Request payload size exceeds the limit", "type": "invalid_request_error", "param": null, "code": "context_length_exceeded"})
    )]
    #[case::gemini_refusing_the_key(
        "gemini",
        400,
        "API key not valid. Please pass a valid API key.",
        401,
        json!({"message": "litellm.AuthenticationError: GeminiException - API key not valid. Please pass a valid API key.", "type": "authentication_error", "param": null, "code": "401"})
    )]
    #[case::vertex_blocking_the_answer(
        "vertex_ai",
        500,
        "The response was blocked.",
        400,
        json!({"message": "litellm.BadRequestError: litellm.ContentPolicyViolationError: Vertex_aiException ContentPolicyViolationError - The response was blocked.", "type": "invalid_request_error", "param": null, "code": "400"})
    )]
    #[case::gemini_out_of_quota(
        "gemini",
        429,
        "Quota exceeded for x",
        429,
        json!({"message": "litellm.RateLimitError: litellm.RateLimitError: geminiException - Quota exceeded for x", "type": "throttling_error", "param": null, "code": "429"})
    )]
    #[case::vertex_overloaded(
        "vertex_ai",
        503,
        "The model is overloaded.",
        500,
        json!({"message": "litellm.InternalServerError: litellm.InternalServerError: vertex_aiException - The model is overloaded.", "type": "internal_server_error", "param": null, "code": "500"})
    )]
    #[case::databricks_reading_a_long_prompt(
        "databricks",
        400,
        "prompt is too long",
        400,
        json!({"message": "litellm.ContextWindowExceededError: litellm.BadRequestError: DatabricksException: Context Window Error - prompt is too long", "type": "invalid_request_error", "param": null, "code": "context_length_exceeded"})
    )]
    #[case::gemini_naming_a_403(
        "gemini",
        403,
        r#"{"error": {"code": 403, "message": "403 forbidden", "status": "X"}}"#,
        403,
        json!({"message": "litellm.BadRequestError: GeminiException BadRequestError - {\"error\": {\"code\": 403, \"message\": \"403 forbidden\", \"status\": \"X\"}}", "type": "permission_error", "param": null, "code": "403", "provider_specific_fields": {"status": "X"}})
    )]
    #[case::vertex_failing_over_a_403(
        "vertex_ai",
        500,
        r#"403 forbidden"#,
        403,
        json!({"message": "litellm.BadRequestError: Vertex_aiException BadRequestError - 403 forbidden", "type": "permission_error", "param": null, "code": "403"})
    )]
    #[case::gemini_reading_a_long_prompt(
        "gemini",
        404,
        r#"{"error":{"message":"This model's maximum context length is 10","type":"invalid_request_error","param":"input","code":"context_length_exceeded"}}"#,
        400,
        json!({"message": r#"litellm.ContextWindowExceededError: litellm.BadRequestError: ContextWindowExceededError: GeminiException - {"error":{"message":"This model's maximum context length is 10","type":"invalid_request_error","param":"input","code":"context_length_exceeded"}}"#, "type": "invalid_request_error", "param": "input", "code": "context_length_exceeded", "provider_specific_fields": {"code": "context_length_exceeded"}})
    )]
    #[case::vertex_wrapping_a_rate_limit(
        "vertex_ai",
        503,
        r#"{"error":{"message":"m","type":"some_error","param":"p","code":429,"metadata":{"a":[1,"x"]},"hint":"h"}}"#,
        429,
        json!({"message": r#"litellm.RateLimitError: litellm.RateLimitError: vertex_aiException - {"error":{"message":"m","type":"some_error","param":"p","code":429,"metadata":{"a":[1,"x"]},"hint":"h"}}"#, "type": "throttling_error", "param": "p", "code": "429", "provider_specific_fields": {"metadata": {"a": [1, "x"]}, "hint": "h"}})
    )]
    #[case::databricks_rejecting_a_request(
        "databricks",
        422,
        "bad gateway",
        400,
        json!({"message": "litellm.BadRequestError: DatabricksException - bad gateway", "type": "invalid_request_error", "param": null, "code": "400"})
    )]
    #[case::databricks_reading_a_long_prompt(
        "databricks",
        400,
        r#"{"error":{"message":"This model's maximum context length is 10","type":"invalid_request_error","param":"input","code":"context_length_exceeded"}}"#,
        400,
        json!({"message": r#"litellm.ContextWindowExceededError: litellm.BadRequestError: DatabricksException: Context Window Error - {"error":{"message":"This model's maximum context length is 10","type":"invalid_request_error","param":"input","code":"context_length_exceeded"}}"#, "type": "invalid_request_error", "param": "input", "code": "context_length_exceeded", "provider_specific_fields": {"code": "context_length_exceeded"}})
    )]
    #[case::a_missing_model_behind_a_server_fault(
        "openai",
        500,
        r#"{"error":{"message":"no such model","type":"invalid_request_error","param":null,"code":"model_not_found"}}"#,
        500,
        json!({"message": "litellm.NotFoundError: OpenAIException - no such model", "type": "internal_server_error", "param": null, "code": "500", "provider_specific_fields": {"code": "model_not_found"}})
    )]
    #[case::a_rejected_request(
        "openai",
        400,
        r#"{"error":{"message":"bad thing","type":"invalid_request_error","param":"input","code":"some_code"}}"#,
        400,
        json!({"message": "litellm.BadRequestError: OpenAIException - bad thing", "type": "invalid_request_error", "param": "input", "code": "400", "provider_specific_fields": {"code": "some_code"}})
    )]
    #[case::a_rejected_key(
        "openai",
        401,
        r#"{"error":{"message":"bad thing","type":"invalid_request_error","param":"input","code":"some_code"}}"#,
        401,
        json!({"message": "litellm.AuthenticationError: OpenAIException - bad thing", "type": "invalid_request_error", "param": "input", "code": "401", "provider_specific_fields": {"code": "some_code"}})
    )]
    #[case::a_forbidden_request(
        "openai",
        403,
        r#"{"error":{"message":"bad thing","type":"invalid_request_error","param":"input","code":"some_code"}}"#,
        403,
        json!({"message": "litellm.PermissionDeniedError: OpenAIException - bad thing", "type": "invalid_request_error", "param": "input", "code": "403", "provider_specific_fields": {"code": "some_code"}})
    )]
    #[case::a_rate_limit_named_by_its_text(
        "openai",
        400,
        r#"{"error":{"message":"slow","type":"requests","param":null,"code":"rate_limit_exceeded"}}"#,
        429,
        json!({"message": "litellm.RateLimitError: RateLimitError: OpenAIException - slow", "type": "throttling_error", "param": null, "code": "429", "provider_specific_fields": {"code": "rate_limit_exceeded"}})
    )]
    #[case::a_rate_limit_status(
        "hosted_vllm",
        429,
        r#"bad gateway"#,
        429,
        json!({"message": "litellm.RateLimitError: RateLimitError: Hosted_vllmException - bad gateway", "type": "throttling_error", "param": null, "code": "429"})
    )]
    #[case::a_server_error(
        "openai",
        500,
        r#"{"error":{"message":"boom","type":"server_error","param":null,"code":null}}"#,
        500,
        json!({"message": "litellm.InternalServerError: InternalServerError: OpenAIException - boom", "type": "internal_server_error", "param": null, "code": "500"})
    )]
    #[case::a_rejected_request_with_a_server_status(
        "openai",
        500,
        r#"{"error":{"message":"bad thing","type":"invalid_request_error","param":"input","code":"some_code"}}"#,
        500,
        json!({"message": "litellm.BadRequestError: OpenAIException - bad thing", "type": "invalid_request_error", "param": "input", "code": "500", "provider_specific_fields": {"code": "some_code"}})
    )]
    #[case::a_backend_error_class_for_a_type(
        "openai",
        400,
        r#"{"error":{"message":"v","type":"BadRequestError","param":null,"code":400}}"#,
        400,
        json!({"message": "litellm.BadRequestError: OpenAIException - v", "type": "invalid_request_error", "param": null, "code": "400"})
    )]
    #[case::a_status_with_no_class(
        "openai",
        409,
        r#"bad gateway"#,
        409,
        json!({"message": "litellm.APIError: APIError: OpenAIException - bad gateway", "type": "invalid_request_error", "param": null, "code": "409"})
    )]
    #[case::a_gateway_timeout(
        "openai",
        504,
        r#"bad gateway"#,
        504,
        json!({"message": "litellm.Timeout: Timeout Error: OpenAIException - bad gateway", "type": "internal_server_error", "param": null, "code": "504"})
    )]
    #[case::an_unavailable_provider(
        "hosted_vllm",
        503,
        r#"bad gateway"#,
        503,
        json!({"message": "litellm.ServiceUnavailableError: ServiceUnavailableError: Hosted_vllmException - bad gateway", "type": "internal_server_error", "param": null, "code": "503"})
    )]
    #[case::a_content_policy(
        "openai",
        400,
        r#"{"error":{"message":"Your request was rejected as a result of our safety system.","type":"invalid_request_error","param":null,"code":"content_policy_violation"}}"#,
        400,
        json!({"message": "litellm.BadRequestError: litellm.ContentPolicyViolationError: ContentPolicyViolationError: OpenAIException - Your request was rejected as a result of our safety system.", "type": "invalid_request_error", "param": null, "code": "400", "provider_specific_fields": {"code": "content_policy_violation"}})
    )]
    #[case::a_context_window(
        "openai",
        400,
        r#"{"error":{"message":"This model's maximum context length is 10","type":"invalid_request_error","param":"input","code":"context_length_exceeded"}}"#,
        400,
        json!({"message": "litellm.ContextWindowExceededError: litellm.BadRequestError: ContextWindowExceededError: OpenAIException - This model's maximum context length is 10", "type": "invalid_request_error", "param": "input", "code": "context_length_exceeded", "provider_specific_fields": {"code": "context_length_exceeded"}})
    )]
    #[case::openai_family_failing_with_a_long_prompts_code(
        "hosted_vllm",
        500,
        r#"{"error":{"message":"odd","type":"server_error","param":null,"code":"context_length_exceeded"}}"#,
        500,
        json!({"message": "litellm.InternalServerError: InternalServerError: Hosted_vllmException - odd", "type": "internal_server_error", "param": null, "code": "context_length_exceeded", "provider_specific_fields": {"code": "context_length_exceeded"}})
    )]
    #[case::openai_family_losing_a_long_prompts_code_behind_a_gateway(
        "hosted_vllm",
        502,
        r#"{"error":{"message":"odd","type":"server_error","param":null,"code":"context_length_exceeded"}}"#,
        502,
        json!({"message": "litellm.BadGatewayError: BadGatewayError: Hosted_vllmException - odd", "type": "internal_server_error", "param": null, "code": "502", "provider_specific_fields": {"code": "context_length_exceeded"}})
    )]
    #[case::openai_limiting_the_rate_with_a_long_prompts_code(
        "openai",
        429,
        r#"{"error":{"message":"got 429 back","type":"invalid_request_error","param":null,"code":"context_length_exceeded"}}"#,
        429,
        json!({"message": "litellm.RateLimitError: RateLimitError: OpenAIException - got 429 back", "type": "throttling_error", "param": null, "code": "429", "provider_specific_fields": {"code": "context_length_exceeded"}})
    )]
    #[case::openai_refusing_by_its_cyber_policy(
        "openai",
        400,
        r#"{"error":{"message":"odd","type":"invalid_request","param":null,"code":"cyber_policy"}}"#,
        400,
        json!({"message": r#"litellm.BadRequestError: litellm.ContentPolicyViolationError: ContentPolicyViolationError: OpenaiException - {"error":{"message":"odd","type":"invalid_request","param":null,"code":"cyber_policy"}}"#, "type": "invalid_request", "param": null, "code": "400", "provider_specific_fields": {"code": "cyber_policy"}})
    )]
    #[case::azure_naming_its_own_fault(
        "azure",
        503,
        r#"{"error":{"message":"Internal server error","code":"some_code"}}"#,
        500,
        json!({"message": r#"litellm.InternalServerError: AzureException Internal server error - {"error":{"message":"Internal server error","code":"some_code"}}"#, "type": "internal_server_error", "param": null, "code": "500", "provider_specific_fields": {"code": "some_code"}})
    )]
    #[case::an_openai_body_naming_an_overflow_only_in_its_code(
        "openai",
        404,
        r#"{"error":{"message":"odd","type":"invalid_request_error","param":null,"code":"context_length_exceeded"}}"#,
        404,
        json!({"message": "litellm.NotFoundError: OpenAIException - odd", "type": "invalid_request_error", "param": null, "code": "context_length_exceeded", "provider_specific_fields": {"code": "context_length_exceeded"}})
    )]
    #[case::another_provider_naming_an_overflow_only_in_its_code(
        "typesafe",
        400,
        r#"{"error":{"message":"odd","type":"invalid_request_error","param":null,"code":"context_length_exceeded"}}"#,
        400,
        json!({"message": r#"litellm.BadRequestError: TypesafeException - {"error":{"message":"odd","type":"invalid_request_error","param":null,"code":"context_length_exceeded"}}"#, "type": "invalid_request_error", "param": null, "code": "400", "provider_specific_fields": {"code": "context_length_exceeded"}})
    )]
    #[case::databricks_rate_limiting_a_long_prompt(
        "databricks",
        429,
        "prompt is too long: 1350057 tokens > 1000000 maximum",
        429,
        json!({"message": "litellm.ContextWindowExceededError: litellm.BadRequestError: DatabricksException: Context Window Error - prompt is too long: 1350057 tokens > 1000000 maximum", "type": "rate_limit_error", "param": null, "code": "context_length_exceeded"})
    )]
    #[case::a_message_with_a_key(
        "typesafe",
        401,
        concat!(
            r#"{"error":{"message":"Incorrect API key provided: "#,
            "sk-",
            "abcdefghijklmnopqrstuvwxyz1234",
            r#"","type":"invalid_request_error","param":null,"code":"invalid_api_key"}}"#
        ),
        401,
        json!({"message": "litellm.AuthenticationError: TypesafeException - {\"error\":{\"message\":\"Incorrect API key provided: REDACTED\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":\"invalid_api_key\"}}", "type": "authentication_error", "param": null, "code": "401", "provider_specific_fields": {"code": "invalid_api_key"}})
    )]
    #[case::a_server_fault_behind_a_400(
        "openai",
        400,
        r#"{"error":{"message":"The server had an error processing your request.","type":"server_error","param":null,"code":null}}"#,
        500,
        json!({"message": "litellm.InternalServerError: OpenAIException - The server had an error processing your request.", "type": "internal_server_error", "param": null, "code": "500"})
    )]
    #[case::extra_error_fields(
        "openai",
        400,
        r#"{"error":{"message":"m","type":"some_error","param":"p","code":429,"metadata":{"a":[1,"x"]},"hint":"h"}}"#,
        400,
        json!({"message": "litellm.BadRequestError: OpenAIException - m", "type": "some_error", "param": "p", "code": "400", "provider_specific_fields": {"metadata": {"a": [1, "x"]}, "hint": "h"}})
    )]
    #[case::an_anthropic_body(
        "openai",
        500,
        r#"{"type":"error","error":{"type":"overloaded_error","message":"busy"}}"#,
        500,
        json!({"message": "litellm.InternalServerError: InternalServerError: OpenAIException - {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"busy\"}}", "type": "internal_server_error", "param": null, "code": "500"})
    )]
    #[case::another_provider(
        "typesafe",
        400,
        r#"{"error":{"message":"bad thing","type":"invalid_request_error","param":"input","code":"some_code"}}"#,
        400,
        json!({"message": "litellm.BadRequestError: TypesafeException - {\"error\":{\"message\":\"bad thing\",\"type\":\"invalid_request_error\",\"param\":\"input\",\"code\":\"some_code\"}}", "type": "invalid_request_error", "param": "input", "code": "400", "provider_specific_fields": {"code": "some_code"}})
    )]
    #[case::another_provider_rate_limited(
        "typesafe",
        429,
        r#"{"error":{"message":"slow","type":"requests","param":null,"code":"rate_limit_exceeded"}}"#,
        429,
        json!({"message": "litellm.RateLimitError: TypesafeException - {\"error\":{\"message\":\"slow\",\"type\":\"requests\",\"param\":null,\"code\":\"rate_limit_exceeded\"}}", "type": "throttling_error", "param": null, "code": "429", "provider_specific_fields": {"code": "rate_limit_exceeded"}})
    )]
    #[case::another_provider_failing(
        "bivia",
        502,
        r#"bad gateway"#,
        502,
        json!({"message": "litellm.BadGatewayError: BiviaException - bad gateway", "type": "internal_server_error", "param": null, "code": "502"})
    )]
    fn a_providers_failure_reads_as_python_answers_it(
        #[case] provider: &str,
        #[case] status: u16,
        #[case] body: &str,
        #[case] answered: u16,
        #[case] expected: Value,
    ) {
        let error = Error::Route(litellm_http::Error::upstream(status, body.into()).into());

        assert_eq!(answer(error, provider), (answered, expected));
    }

    #[rstest]
    #[case::openai("openai", 400, LONG_PROMPT, Some((FailureKind::ContextWindowExceeded, 400)))]
    #[case::gemini("gemini", 404, LONG_PROMPT, Some((FailureKind::ContextWindowExceeded, 400)))]
    #[case::openrouter_by_status("openrouter", 400, LONG_PROMPT, None)]
    #[case::typesafe_by_status("typesafe", 400, LONG_PROMPT, None)]
    #[case::vertex_blocking("vertex_ai", 500, "The response was blocked.", Some((FailureKind::ContentPolicyViolation, 400)))]
    #[case::azure_filtering(
        "azure",
        400,
        r#"{"error":{"code":"content_filter","innererror":{"code":"ResponsibleAIPolicyViolation"}}}"#,
        Some((FailureKind::ContentPolicyViolation, 400))
    )]
    #[case::openai_naming_its_cyber_policy(
        "openai",
        400,
        r#"{"error":{"message":"odd","code":"cyber_policy"}}"#,
        Some((FailureKind::ContentPolicyViolation, 400))
    )]
    #[case::openai_naming_a_policy_code(
        "openai",
        400,
        r#"{"error":{"message":"x","code":"content_policy_violation"}}"#,
        None
    )]
    #[case::a_rate_limit("openai", 429, "slow", None)]
    fn the_fallback_follows_the_exception_python_raises(
        #[case] provider: &str,
        #[case] status: u16,
        #[case] body: &str,
        #[case] expected: Option<(FailureKind, u16)>,
    ) {
        assert_eq!(
            DecisionsFailure::fallback_kind(status, body, provider),
            expected
        );
    }

    #[rstest]
    fn a_missing_key_is_told_as_python_tells_it() {
        let error = Error::Route(InferenceError::Auth(litellm_auth::Error::MissingApiKey {
            provider: "nace",
            environment_variable: "NACE_API_KEY",
        }));

        assert_eq!(
            answer(error, "nace"),
            (
                401,
                json!({
                    "message": "litellm.AuthenticationError: Missing API key for Decisions provider 'nace'",
                    "type": "authentication_error",
                    "param": null,
                    "code": "401",
                })
            )
        );
    }

    #[rstest]
    #[case::openai("openai", "OpenaiException")]
    #[case::hosted_vllm("hosted_vllm", "Hosted_vllmException")]
    fn an_unreadable_answer_is_an_internal_server_error(
        #[case] provider: &str,
        #[case] label: &str,
    ) {
        let detail = ErrorDetail::DecisionsResponse("a choice has no confidence".to_owned());
        let error = Error::Route(InferenceError::invalid_response(detail));

        assert_eq!(
            answer(error, provider),
            (
                500,
                json!({
                    "message": format!("litellm.InternalServerError: {label} - a choice has no confidence"),
                    "type": "internal_server_error",
                    "param": null,
                    "code": "500",
                })
            )
        );
    }

    #[rstest]
    fn a_missing_model_is_a_bad_request() {
        let refusal = ErrorDetail::Decisions(DecisionsRefusal::MissingModel);
        let error = Error::Route(InferenceError::invalid_request(refusal));

        assert_eq!(
            answer(error, "openai"),
            (
                400,
                json!({
                    "message": "litellm.BadRequestError: A model name is required for the Decisions API",
                    "type": "invalid_request_error",
                    "param": null,
                    "code": "400",
                })
            )
        );
    }

    #[rstest]
    #[case::all_cooling(true, 2.1, "all_deployments_in_cooldown", Some("3"))]
    #[case::some_cooling(false, 5.0, "rate_limit_error", Some("5"))]
    #[case::no_cooldown(true, 0.0, "all_deployments_in_cooldown", None)]
    #[tokio::test]
    async fn a_group_in_cooldown_is_told_as_the_router_tells_it(
        #[case] all_cooling: bool,
        #[case] cooldown: f64,
        #[case] kind: &str,
        #[case] retry_after: Option<&str>,
    ) {
        let error = Error::from(NoDeployments {
            model: "primary".to_owned(),
            cooldown,
            all_cooling,
            pre_call_checks: false,
            cooling: Vec::new(),
        });
        let failure = CallFailure::from_error(&error, None, None);
        let decisions = DecisionsFailure::of(&error, None, &failure).map(Box::new);
        let ended = Ended {
            decisions,
            ..Ended::from(error)
        };

        let response = ended.response(ErrorFormat::Decisions, None);
        let told = response.headers().get("retry-after").cloned();
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&body).unwrap();

        assert_eq!(
            told.as_ref().map(|told| told.to_str().unwrap()),
            retry_after
        );
        assert_eq!(body["error"]["type"], kind);
    }

    #[rstest]
    fn a_refusal_keeps_its_own_type_code_and_headers() {
        let error = Error::Refused(Refusal {
            kind: Some("budget_exceeded".to_owned()),
            ..Refusal::new(StatusCode::TOO_MANY_REQUESTS, "over budget")
        });
        let failure = CallFailure::from_error(&error, None, None);

        assert_eq!(DecisionsFailure::of(&error, None, &failure), None);
    }
}
