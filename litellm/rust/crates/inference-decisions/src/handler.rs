//! Port of `send`: the provider call and the response in the caller's format

use litellm_llms::{
    ErrorDetail, base_llm::decisions::error::DecisionsRefusal,
    base_llm::decisions::transformation::ir_to_systemone_response,
    openai::decisions::transformation::ir_to_openai_response,
};
use litellm_llms_types::formats::decisions::{
    DecisionsIRAnswer, DecisionsIRQuestion, DecisionsIRRequest, DecisionsIRResponse,
};

use bytes::Bytes;
use litellm_host::interceptors::{
    Cost, ExecutionFacts, Interceptors, ProviderIdentity, RawResponse, RequestContext,
    ResponseHead, ResultSource, WireRequest,
};
use litellm_host::lifecycle::{CallEvent, ExecutionEvent};
use litellm_host::observation::ObservationSender;

use litellm_secret_value::SecretValue;

use crate::{
    Error,
    prepare::{CallerFormat, PreparedCall},
    refuse,
    types::{DecisionsReply, DecisionsResponseBody},
};

pub(crate) async fn send(
    http: &litellm_http::Client,
    interceptors: &impl Interceptors<Error>,
    observers: Option<&ObservationSender>,
    call: PreparedCall,
) -> Result<DecisionsReply, Error> {
    let provider = call.provider_name();
    let body = call
        .config
        .transform_decisions_request(&call.model, &call.request)
        .map_err(|error| {
            refuse(DecisionsRefusal::CannotServe {
                provider: provider.to_owned(),
                reason: error.reason,
            })
        })?;
    let headers = call.config.validate_environment(
        &call.headers,
        call.api_key.as_ref().map(SecretValue::expose),
    );
    let url = call.config.get_complete_url(&call.api_base, &call.model);
    let context = RequestContext {
        model: call.model.clone(),
        custom_llm_provider: provider.to_owned(),
        optional_params: body.clone(),
        secret_fields: Vec::new(),
        api_key: call.api_key.clone(),
        host_transport: false,
        prompt_cache: Default::default(),
    };
    let wire = interceptors
        .before_provider_request(WireRequest { url, headers, body }, context)
        .await?;
    let sent_body =
        Bytes::from(serde_json::to_vec(&wire.body).map_err(litellm_http::Error::request_body)?);
    let request = litellm_http::outbound::json_bytes(
        &wire.url,
        &wire.headers,
        sent_body.clone(),
        call.timeout,
    )?;
    let response = litellm_inference::outbound::send(request, http).await?;
    let status = response.status();
    let response_headers = response.headers().clone();
    let bytes = response.bytes().await.map_err(litellm_http::Error::from)?;
    let text = String::from_utf8_lossy(&bytes).into_owned();
    let header_pairs = litellm_http::request::header_pairs(&response_headers);
    let raw = RawResponse::new(text.clone());
    if let Some(observers) = observers {
        observers.emit(CallEvent::Execution(
            ExecutionEvent::ProviderResponseReceived { raw: raw.clone() },
        ));
    }
    interceptors
        .after_provider_response(raw.with_head(ResponseHead {
            status: status.as_u16(),
            headers: header_pairs.clone(),
            sent_body,
            streamed: false,
        }))
        .await?;
    if !status.is_success() {
        return Err(litellm_http::Error::upstream_with_headers(
            status.as_u16(),
            text,
            header_pairs,
        )
        .into());
    }
    let response = call
        .config
        .transform_decisions_response(&response_headers, &bytes, &call.request)
        .map_err(|error| {
            Error::invalid_response(ErrorDetail::invalid("Decisions response", error)).after_send()
        })?;
    let reply = reply(response, call);
    let reported = reply.provider_cost.and_then(serde_json::Number::from_f64);
    interceptors
        .result_ready(ExecutionFacts {
            provider: ProviderIdentity {
                model: reply.model.clone(),
                provider: provider.to_owned(),
            },
            source: ResultSource::Provider,
            cost: Cost::settle(&ResultSource::Provider, reported),
        })
        .await?;
    Ok(reply)
}

fn reply(response: DecisionsIRResponse, call: PreparedCall) -> DecisionsReply {
    let provider_cost = call.config.provider_reported_cost(&response);
    let custom_llm_provider = call.provider_name();
    let answers = caller_answers(
        &call.caller_questions,
        &call.request.questions,
        response.answers,
    );
    let caller_request = DecisionsIRRequest {
        questions: call.caller_questions,
        ..call.request
    };
    let caller_response = DecisionsIRResponse {
        answers,
        ..response
    };
    let body = match call.format {
        CallerFormat::SystemOne => DecisionsResponseBody::SystemOne(ir_to_systemone_response(
            &caller_response,
            &caller_request,
        )),
        CallerFormat::OpenAi => DecisionsResponseBody::OpenAi(ir_to_openai_response(
            &caller_response,
            &caller_request,
            &call.requested_model,
            call.config.openai_evidence_fields(),
        )),
    };
    DecisionsReply {
        body,
        custom_llm_provider,
        model: call.model,
        response_model: caller_response.model,
        usage: caller_response.usage,
        provider_cost,
    }
}

/// One answer per question the caller asked. A question dropped before the send is a refusal
fn caller_answers(
    caller_questions: &[DecisionsIRQuestion],
    sent_questions: &[DecisionsIRQuestion],
    answers: Vec<DecisionsIRAnswer>,
) -> Vec<DecisionsIRAnswer> {
    let mut sent = answers.into_iter();
    caller_questions
        .iter()
        .map(|question| {
            if sent_questions.contains(question) {
                sent.next().unwrap_or(DecisionsIRAnswer::Refusal)
            } else {
                DecisionsIRAnswer::Refusal
            }
        })
        .collect()
}
