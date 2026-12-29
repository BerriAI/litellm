//! Port of `send`: the provider call and the response in the caller's format

use litellm_llms::{
    ErrorDetail,
    base_llm::decisions::transformation::{
        DecisionsResponseError, SentRequest, ir_to_systemone_response,
    },
    openai::decisions::transformation::ir_to_openai_response,
};
use litellm_llms_types::formats::decisions::{
    DecisionsIRAnswer, DecisionsIRQuestion, DecisionsIRRequest, DecisionsIRResponse,
    DecisionsIRUsage,
};

use bytes::Bytes;
use litellm_host::interceptors::{
    Cost, ExecutionFacts, Interceptors, ProviderIdentity, RawResponse, RequestContext,
    ResponseHead, ResultSource, WireRequest,
};
use litellm_host::lifecycle::{CallEvent, ExecutionEvent};
use litellm_host::observation::ObservationSender;

use litellm_cost::candidates::TokenPricing;
use litellm_http::Phases;
use litellm_inference::outbound::send_in_phases;
use litellm_secret_value::SecretValue;
use serde_json::Number;

use crate::{
    Error,
    credentials::{HostCredentials, UnsignedRequest},
    prepare::PreparedCall,
    pricing::{PricedDecision, ReportedCost},
    types::{CallerFormat, DecisionsReply, DecisionsResponseBody},
};

pub(crate) async fn send(
    http: &litellm_http::Client,
    interceptors: &impl Interceptors<Error>,
    observers: Option<&ObservationSender>,
    pricing: Option<&dyn TokenPricing>,
    host: Option<&dyn HostCredentials>,
    mut call: PreparedCall,
) -> Result<DecisionsReply, Error> {
    let provider = call.provider_name();
    let body = call.provider_body()?;
    let mut headers = call.config.validate_environment(
        &call.headers,
        call.api_key.as_ref().map(SecretValue::expose),
    );
    headers.append(&mut call.auth_headers);
    let url = call.config.get_complete_url(&call.api_base, &call.model);
    let context = RequestContext {
        model: call.model.clone(),
        custom_llm_provider: provider.to_owned(),
        optional_params: call.logged_body.take().unwrap_or_else(|| body.clone()),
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
    let signed = match host {
        Some(host) => {
            let unsigned = UnsignedRequest {
                api_base: &call.api_base,
                url: &wire.url,
                headers: &wire.headers,
                body: &sent_body,
                has_api_key: call.api_key.is_some(),
            };
            host.sign(call.provider, unsigned).await?
        }
        None => None,
    };
    let headers = signed.unwrap_or_else(|| call.config.sign_request(wire.headers, &call.api_base));
    let request =
        litellm_http::outbound::json_bytes(&wire.url, &headers, sent_body.clone(), call.timeout)?;
    let response = match call.connect_timeout.zip(call.timeout) {
        Some((connect, read)) => {
            send_in_phases(request, http, Phases { connect, read }, false).await?
        }
        None => litellm_inference::outbound::send(request, http).await?,
    };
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
    let sent = SentRequest {
        model: &call.model,
        url: &wire.url,
    };
    let response = call
        .config
        .transform_decisions_response(&sent, &response_headers, &bytes, &call.request)
        .map_err(|error| match error {
            DecisionsResponseError::Upstream { status, message } => {
                litellm_http::Error::upstream(status, message).into()
            }
            error => {
                Error::invalid_response(ErrorDetail::DecisionsResponse(error.describe(provider)))
                    .after_send()
            }
        })?;
    let response = with_told_usage(response, call.format);
    let provider_cost = call.config.provider_reported_cost(&response);
    let cost = cost(&call, &response, provider_cost, pricing);
    let reply = reply(response, call, provider_cost);
    interceptors
        .result_ready(ExecutionFacts {
            provider: ProviderIdentity {
                model: reply.model.clone(),
                provider: provider.to_owned(),
            },
            source: ResultSource::Provider,
            cost,
        })
        .await?;
    Ok(reply)
}

/// An OpenAI answer always tells its caller a usage, zeros when the provider reported none, and is billed and logged by
/// the usage it tells
fn with_told_usage(response: DecisionsIRResponse, format: CallerFormat) -> DecisionsIRResponse {
    let told = (format == CallerFormat::OpenAi).then(DecisionsIRUsage::default);
    DecisionsIRResponse {
        usage: response.usage.or(told),
        ..response
    }
}

/// The provider's own figure, or the call priced over the host's price table
fn cost(
    call: &PreparedCall,
    response: &DecisionsIRResponse,
    provider_cost: Option<f64>,
    pricing: Option<&dyn TokenPricing>,
) -> Cost {
    let reported = ReportedCost::of(
        call.provider,
        provider_cost,
        response.usage.as_ref(),
        call.format,
    );
    let (Some(pricing), Some(identity)) = (pricing, &call.pricing) else {
        let amount = reported.and_then(|reported| Number::from_f64(reported.amount.get()));
        return Cost::settle(&ResultSource::Provider, amount);
    };
    PricedDecision {
        provider: call.provider,
        request_model: &call.model,
        response_model: response.model.as_deref(),
        identity,
        usage: response.usage.as_ref(),
        format: call.format,
        reported,
    }
    .cost(pricing, jiff::Timestamp::now())
}

fn reply(
    response: DecisionsIRResponse,
    call: PreparedCall,
    provider_cost: Option<f64>,
) -> DecisionsReply {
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
        api_base: call.api_base,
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
