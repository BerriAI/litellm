//! HTTP handlers for the two public decisions request shapes.

use axum::{
    Json,
    response::{IntoResponse, Response},
};
use litellm_host::call::CallOutput;
use litellm_inference_decisions::{
    DecisionsCall, DecisionsFormat, normalize_decisions, normalize_systemone, render_response,
};
use litellm_llms_types::formats::{
    chat_completions::ChatCompletionsUsage,
    decisions::{DecisionsIRRequest, DecisionsIRUsage, DecisionsRequest, SystemOneRequest},
};
use litellm_router_core::{Attempt, Op};
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

use crate::{
    BodyError, Checked, Error, Gateway, JsonObject,
    error::ErrorFormat,
    hooks::CallType,
    model_restamp::{NamesModel, ReportedModel, Stamp},
    record::Recorder,
    routing::{self, Host, Prompt, RouteAttempt},
    serve::{self, Call, Endpoint},
    stream_event::Counts,
};

pub(crate) async fn decisions<H: Host>(Checked { call, body }: Checked<H, JsonObject>) -> Response {
    serve::run(&call, body.map(|JsonObject(body)| body), |body| {
        DecisionsAttempt::new(&call, body, DecisionsFormat::OpenAi)
    })
    .await
}

pub(crate) async fn systemone<H: Host>(Checked { call, body }: Checked<H, JsonObject>) -> Response {
    serve::run(&call, body.map(|JsonObject(body)| body), |body| {
        DecisionsAttempt::new(&call, body, DecisionsFormat::SystemOne).map(SystemOneAttempt)
    })
    .await
}

struct DecisionsOutput {
    body: Value,
    usage: Option<DecisionsIRUsage>,
}

struct SystemOneAttempt<'a, H>(DecisionsAttempt<'a, H>);

struct DecisionsAttempt<'a, H> {
    gateway: &'a Gateway<H>,
    request: DecisionsIRRequest,
    format: DecisionsFormat,
    model: String,
}

impl<'a, H: Host> DecisionsAttempt<'a, H> {
    fn new(
        call: &'a Call<H>,
        body: Map<String, Value>,
        format: DecisionsFormat,
    ) -> Result<Self, Error> {
        let value = Value::Object(body);
        let (model, request) = match format {
            DecisionsFormat::OpenAi => {
                let request = parse::<DecisionsRequest>(value)?;
                let model = request.model.clone();
                (model, normalize_decisions(&request)?)
            }
            DecisionsFormat::SystemOne => {
                let request = parse::<SystemOneRequest>(value)?;
                let model = request.model.clone();
                (model, normalize_systemone(&request)?)
            }
        };
        Ok(Self {
            gateway: &call.gateway,
            request,
            format,
            model,
        })
    }
}

fn parse<T: DeserializeOwned>(value: Value) -> Result<T, Error> {
    serde_json::from_value(value).map_err(|error| Error::InvalidBody(BodyError::Json(error)))
}

impl<H: Host> Endpoint for DecisionsAttempt<'_, H> {
    const CALL_TYPE: CallType = CallType::Decisions;
    const OP: Op = Op::DECISIONS;
    const PATH: &'static str = "/decisions";
    const ERRORS: ErrorFormat = ErrorFormat::OpenAi;

    fn usage(counts: Counts) -> Option<ChatCompletionsUsage> {
        Some(counts.messages_usage())
    }

    fn response_id(_: &Self::Output) -> Option<String> {
        None
    }

    fn streamed(_: &Map<String, Value>) -> bool {
        false
    }

    fn render(output: Self::Output, reported: ReportedModel<'_>) -> Result<Response, Error> {
        let answer: CallOutput<Value, (), litellm_framer::sse::SseBlock, std::convert::Infallible> =
            CallOutput::Complete(output.body);
        let answer = reported.answer(answer, decision_stamp);
        let CallOutput::Complete(answer) = answer else {
            return Err(Error::Internal);
        };
        Ok(Json(answer).into_response())
    }
}

impl<H: Host> Endpoint for SystemOneAttempt<'_, H> {
    const CALL_TYPE: CallType = CallType::SystemOne;
    const OP: Op = Op::DECISIONS;
    const PATH: &'static str = "/systemone";
    const ERRORS: ErrorFormat = ErrorFormat::OpenAi;

    fn usage(counts: Counts) -> Option<ChatCompletionsUsage> {
        <DecisionsAttempt<'_, H> as Endpoint>::usage(counts)
    }

    fn response_id(output: &Self::Output) -> Option<String> {
        <DecisionsAttempt<'_, H> as Endpoint>::response_id(output)
    }

    fn streamed(body: &Map<String, Value>) -> bool {
        <DecisionsAttempt<'_, H> as Endpoint>::streamed(body)
    }

    fn render(output: Self::Output, reported: ReportedModel<'_>) -> Result<Response, Error> {
        <DecisionsAttempt<'_, H> as Endpoint>::render(output, reported)
    }
}

impl<H: Host> RouteAttempt for DecisionsAttempt<'_, H> {
    type Output = DecisionsOutput;

    fn prompt(&self) -> Option<Prompt<'_>> {
        None
    }

    async fn run(&self, attempt: &Attempt) -> Result<Self::Output, Error> {
        let deployment = &attempt.deployment;
        let call = DecisionsCall {
            model: deployment.params.model.clone(),
            custom_llm_provider: deployment.params.custom_llm_provider.clone(),
            api_key: deployment
                .params
                .api_key
                .as_ref()
                .map(|value| value.expose().to_owned()),
            api_base: deployment.params.api_base.clone(),
            timeout: routing::timeout(deployment, attempt.timeout, false, None),
            request: self.request.clone(),
        };
        let response = self.gateway.decisions.execute(call, &Recorder).await?;
        let body = render_response(
            &self.request,
            &response,
            self.format,
            response.model.as_deref().unwrap_or(&self.model),
        );
        Ok(DecisionsOutput {
            body,
            usage: response.usage,
        })
    }

    fn counts(output: &Self::Output) -> Option<Counts> {
        let usage = output.usage.as_ref()?;
        Some(Counts {
            input_tokens: Some(usage.input_tokens),
            output_tokens: Some(usage.output_tokens),
            cache_creation_input_tokens: Some(usage.cache_write_tokens),
            cache_read_input_tokens: Some(usage.cached_tokens),
        })
    }
}

impl<H: Host> RouteAttempt for SystemOneAttempt<'_, H> {
    type Output = DecisionsOutput;

    fn prompt(&self) -> Option<Prompt<'_>> {
        self.0.prompt()
    }

    async fn run(&self, attempt: &Attempt) -> Result<Self::Output, Error> {
        self.0.run(attempt).await
    }

    fn counts(output: &Self::Output) -> Option<Counts> {
        <DecisionsAttempt<'_, H> as RouteAttempt>::counts(output)
    }
}

fn decision_stamp(_: &str, _: &str) -> Stamp {
    Stamp::Never
}

impl NamesModel for Value {
    fn naming(mut self, model: &str) -> Self {
        if let Some(object) = self.as_object_mut() {
            object.insert("model".into(), Value::String(model.into()));
        }
        self
    }
}
