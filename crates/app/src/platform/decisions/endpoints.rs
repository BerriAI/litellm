//! The three call endpoints of the decisions family (design §8.23.3). Decisions and SystemOne are
//! two formats of one call: the request is read into the format-neutral questions, a deployment
//! answers them, and the answers go back in the caller's format with the caller's keys and order.

use std::collections::BTreeMap;

use futures_util::future::BoxFuture;
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::controls::MockControls;
use litellm_domain::cost::bound::UpperBound;
use litellm_domain::cost::meter::{InputUnit, Meter, OutputUnit, TokenKind};
use litellm_domain::decisions::ir::{IrAnswer, IrRequest, IrResponse, IrUsage};
use litellm_domain::decisions::{openai, systemone};
use litellm_domain::ids::ModelGroupId;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::detail::EndpointFamily;
use litellm_domain::usage::{Usage, UsageSource};
use litellm_ports::decisions::{DecisionsCall, DecisionsProvider, ExtractionCall};
use litellm_ports::media::MediaBody;
use litellm_ports::provider::{
    Call, CallResult, FrozenBody, Outcome, Protocol, ProviderId, ProviderPorts, UpstreamError,
};
use litellm_protocol::Extra;
use litellm_protocol::decisions::{
    DecisionsRequest, DecisionsResponse, ExtractionRequest, ExtractionResponse, SystemOneRequest,
    SystemOneResponse,
};
use rust_decimal::prelude::ToPrimitive;
use serde_json::{Value, json};

use super::{DecisionsForm, caller_ir, ir_text, unsupported, validated, validated_extraction};
use crate::auth::Principal;
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::inference::media::{never_streams, no_output_cap, prepare_media, user_identities};
use crate::inference::{CallEndpoint, InferenceConfig, Never, PipelineServices, Prepared};
use crate::router::group_deployments;

fn client_fault() -> UpstreamError {
    UpstreamError {
        class: UpstreamErrorClass::BadRequest,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    }
}

fn provider_fault() -> UpstreamError {
    UpstreamError {
        class: UpstreamErrorClass::Server,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: true,
    }
}

fn text_of(body: &Extra, key: &str) -> Option<String> {
    body.get(key).and_then(Value::as_str).map(str::to_owned)
}

fn identities_of(body: &Extra, form: Option<DecisionsForm>) -> RequestIdentities {
    let user = text_of(body, "user");
    RequestIdentities {
        safety_identifier: match form {
            Some(DecisionsForm::OpenAi) => text_of(body, "safety_identifier"),
            Some(DecisionsForm::SystemOne) | None => None,
        },
        ..user_identities(user.as_ref())
    }
}

/// The call with another request and the request it had, everything else of the attempt kept.
fn recalled<'a, A, B>(call: Call<'a, A>, request: B) -> (A, Call<'a, B>) {
    let Call {
        request: caller,
        deployment,
        credentials,
        timeouts,
        request_budget,
        cancel,
        span,
        attempt_index,
        session_id,
        client_headers,
    } = call;
    (
        caller,
        Call {
            request,
            deployment,
            credentials,
            timeouts,
            request_budget,
            cancel,
            span,
            attempt_index,
            session_id,
            client_headers,
        },
    )
}

/// The input and output tokens the admission bound reserved.
fn bounded_tokens(bound: &UpperBound) -> (Option<u64>, Option<u64>) {
    let tokens = |meter: Meter| {
        bound
            .units
            .get(&meter)
            .and_then(|quantity| quantity.value().ceil().to_u64())
    };
    (
        tokens(Meter::Input(InputUnit::Token(TokenKind::Text))),
        tokens(Meter::Output(OutputUnit::Token(TokenKind::Text))),
    )
}

/// A call that reported no usage settles at what was reserved for it, never at zero.
fn unreported(usage: &Usage) -> bool {
    usage.usage_source == UsageSource::Estimated
        && usage.prompt_total().is_ok_and(|total| total == 0)
}

fn at_reserved(usage: Usage, bound: &UpperBound) -> Usage {
    let (input, output) = bounded_tokens(bound);
    if input.is_none() && output.is_none() {
        return usage;
    }
    tracing::info!(
        event = "decisions_tokens_settled_at_upper_bound",
        "the upstream billed no tokens"
    );
    Usage {
        input_uncached: input.unwrap_or(usage.input_uncached),
        output_text: output.unwrap_or(usage.output_text),
        service: BTreeMap::new(),
        usage_source: UsageSource::Estimated,
        ..usage
    }
}

/// What the call reported, or what the call itself says when it reported nothing.
fn metered(usage: Usage) -> Usage {
    if crate::inference::media::unmetered(&usage) {
        Usage {
            usage_source: UsageSource::Estimated,
            requests: usage.requests.max(1),
            ..usage
        }
    } else {
        Usage {
            requests: usage.requests.max(1),
            ..usage
        }
    }
}

/// Whether some deployment of the group can take the request, else why none can.
fn screened<A: ApiAuthentication + 'static>(
    svc: &PipelineServices<A>,
    principal: &Principal,
    group: ModelGroupId,
    ir: &IrRequest,
) -> Result<(), AppError> {
    let snapshot = svc.snapshot.load();
    let rows = group_deployments(&snapshot, principal, group);
    let verdicts: Vec<Vec<&'static str>> = rows
        .iter()
        .filter_map(|row| {
            let ports = svc.providers.get(&ProviderId(row.provider.clone()))?;
            let port = ports.families.decisions.as_ref()?;
            let base = crate::inference::deployment_url(row)?;
            let view = litellm_ports::provider::DeploymentView {
                row,
                captured_model: None,
                base_url: &base,
                provider_params: &row.params.provider,
                flags: None,
            };
            Some(unsupported(ir, &port.caps(&view)))
        })
        .collect();
    match verdicts.iter().find(|refused| refused.is_empty()) {
        Some(_) => Ok(()),
        None => match verdicts.first() {
            Some(refused) => Err(AppError::InvalidRequest {
                reason: format!("the model does not support: {}", refused.join(", ")),
            }),
            None => Ok(()),
        },
    }
}

fn answered(
    form: DecisionsForm,
    ir: &IrRequest,
    response: &IrResponse,
    requested_model: &str,
) -> Result<Value, UpstreamError> {
    match form {
        DecisionsForm::OpenAi => openai::response_from_ir(response, ir, requested_model)
            .map(|response| response.to_json()),
        DecisionsForm::SystemOne => {
            systemone::response_from_ir(response, ir).map(|response| response.to_json())
        }
    }
    .map_err(|_| provider_fault())
}

async fn decide(
    port: &dyn DecisionsProvider,
    caller: (&str, &Extra),
    call: Call<'_, ()>,
    form: DecisionsForm,
) -> Result<(Value, Usage), UpstreamError> {
    let (model, body) = caller;
    let ir = caller_ir(form, body).map_err(|_| client_fault())?;
    let refused = unsupported(&ir, &port.caps(call.deployment));
    if !refused.is_empty() {
        tracing::warn!(
            event = "decisions_request_refused",
            unsupported = refused.join(","),
            "the deployment cannot take the request"
        );
        return Err(client_fault());
    }
    let (_, call) = recalled(
        call,
        DecisionsCall {
            request: ir.clone(),
        },
    );
    let (response, usage) = port.decide(call).await?;
    Ok((answered(form, &ir, &response, model)?, metered(usage)))
}

/// What a `mock` control answers: the questions refused, no tokens used.
fn mock_answers(
    form: DecisionsForm,
    body: &Extra,
    model: &str,
) -> Result<Value, serde_json::Error> {
    let ir = caller_ir(form, body).map_err(|error| serde::de::Error::custom(error.to_string()))?;
    let response = IrResponse {
        model: Some(model.to_owned()),
        answers: ir.questions.iter().map(|_| IrAnswer::Refusal).collect(),
        usage: Some(IrUsage::default()),
        extra: serde_json::Map::new(),
    };
    answered(form, &ir, &response, model)
        .map_err(|_| serde::de::Error::custom("the mock answer does not fit the questions"))
}

macro_rules! decisions_endpoint {
    ($endpoint:ident, $request:ty, $response:ident, $form:expr, $doc:literal) => {
        #[doc = $doc]
        pub struct $endpoint;

        impl CallEndpoint for $endpoint {
            type Req = $request;
            type Resp = $response;
            type Chunk = Never;
            const PROTOCOL: Protocol = Protocol::Decisions;
            const DONE: Option<&'static [u8]> = None;
            const GENERATES: bool = false;
            const STRICT_BODY: bool = true;

            no_output_cap!($request);
            never_streams!($request);

            /// None: `check` reads the body into the decisions format, which refuses every key it
            /// does not define, nested ones included (user ruling 122).
            fn unknown_keys(_: &$request) -> Vec<String> {
                Vec::new()
            }

            fn model(req: &$request) -> &str {
                &req.model
            }

            fn n(_: &$request) -> u32 {
                1
            }

            fn frozen_body(req: &$request) -> FrozenBody {
                let request = caller_ir($form, &req.body).unwrap_or_else(|_| IrRequest {
                    input: litellm_domain::decisions::ir::Input::State {
                        state: Value::Null,
                        images: Vec::new(),
                    },
                    questions: Vec::new(),
                    safety_identifier: None,
                    assets: BTreeMap::new(),
                    audio: Vec::new(),
                    videos: Vec::new(),
                });
                FrozenBody::Media(MediaBody::Decisions(DecisionsCall { request }))
            }

            fn identities(req: &$request) -> RequestIdentities {
                identities_of(&req.body, Some($form))
            }

            fn prefix_messages(_: &$request) -> Vec<Vec<u8>> {
                Vec::new()
            }

            fn estimate_text(req: &$request) -> String {
                caller_ir($form, &req.body)
                    .map(|ir| ir_text(&ir))
                    .unwrap_or_default()
            }

            fn settles_at_bound(usage: &Usage) -> bool {
                unreported(usage)
            }

            fn at_bound(usage: Usage, bound: &UpperBound) -> Usage {
                at_reserved(usage, bound)
            }

            fn check(req: &$request, _: &InferenceConfig) -> Result<(), String> {
                match validated($form, &req.body) {
                    Ok(_) => Ok(()),
                    Err(AppError::InvalidRequest { reason }) => Err(reason),
                    Err(AppError::Platform(_)) => Ok(()),
                    Err(other) => Err(other.client_message()),
                }
            }

            fn prepare<'a, A: ApiAuthentication + 'static>(
                svc: &'a PipelineServices<A>,
                principal: &'a Principal,
                group: ModelGroupId,
                req: $request,
            ) -> BoxFuture<'a, Result<Prepared<$request>, AppError>> {
                Box::pin(async move {
                    let ir = validated($form, &req.body)?;
                    let prepared = prepare_media::<Self, A>(
                        svc,
                        principal,
                        group,
                        req,
                        EndpointFamily::Decisions,
                    )
                    .await?;
                    screened(svc, principal, group, &ir)?;
                    Ok(prepared)
                })
            }

            fn invoke<'a>(
                ports: &'a ProviderPorts,
                call: Call<'a, $request>,
            ) -> Option<CallResult<'a, $response, Never>> {
                ports.families.decisions.as_ref().map(|port| {
                    let result: CallResult<'a, $response, Never> = Box::pin(async move {
                        let (request, call) = recalled(call, ());
                        let (answer, usage) = decide(
                            port.as_ref(),
                            (request.model.as_str(), &request.body),
                            call,
                            $form,
                        )
                        .await?;
                        Ok(Outcome::Complete($response(answer), usage))
                    });
                    result
                })
            }

            fn mock_response(
                req: &$request,
                model: &str,
                _: &MockControls,
                _: &str,
                _: u64,
            ) -> Result<$response, serde_json::Error> {
                mock_answers($form, &req.body, model).map($response)
            }
        }
    };
}

decisions_endpoint!(
    DecisionsEndpoint,
    DecisionsRequest,
    DecisionsResponse,
    DecisionsForm::OpenAi,
    "`POST /v1/decisions`: the OpenAI Decisions form."
);

decisions_endpoint!(
    SystemOneEndpoint,
    SystemOneRequest,
    SystemOneResponse,
    DecisionsForm::SystemOne,
    "`POST /v1/systemone`: the SystemOne form."
);

/// `POST /v1/extraction`: fields read out of a text and images. Open to every caller with a key.
pub struct ExtractionEndpoint;

impl CallEndpoint for ExtractionEndpoint {
    type Req = ExtractionRequest;
    type Resp = ExtractionResponse;
    type Chunk = Never;
    const PROTOCOL: Protocol = Protocol::Extraction;
    const DONE: Option<&'static [u8]> = None;
    const GENERATES: bool = false;
    const STRICT_BODY: bool = true;

    no_output_cap!(ExtractionRequest);
    never_streams!(ExtractionRequest);

    /// None: `check` reads the body into the extraction format, which refuses every key it does
    /// not define, nested ones included (user ruling 122).
    fn unknown_keys(_: &ExtractionRequest) -> Vec<String> {
        Vec::new()
    }

    fn model(req: &ExtractionRequest) -> &str {
        &req.model
    }

    fn n(_: &ExtractionRequest) -> u32 {
        1
    }

    fn frozen_body(req: &ExtractionRequest) -> FrozenBody {
        let request = validated_extraction(&req.body).unwrap_or_else(|_| {
            litellm_domain::decisions::extraction::ExtractionRequest {
                state: String::new(),
                fields: Vec::new(),
                images: Vec::new(),
                reference_date: None,
                options: None,
            }
        });
        FrozenBody::Media(MediaBody::Extraction(ExtractionCall { request }))
    }

    fn identities(req: &ExtractionRequest) -> RequestIdentities {
        identities_of(&req.body, None)
    }

    fn prefix_messages(_: &ExtractionRequest) -> Vec<Vec<u8>> {
        Vec::new()
    }

    fn estimate_text(req: &ExtractionRequest) -> String {
        validated_extraction(&req.body)
            .map(|request| {
                std::iter::once(request.state)
                    .chain(
                        request
                            .fields
                            .into_iter()
                            .filter_map(|(_, field)| field.instructions),
                    )
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .unwrap_or_default()
    }

    fn settles_at_bound(usage: &Usage) -> bool {
        unreported(usage)
    }

    fn at_bound(usage: Usage, bound: &UpperBound) -> Usage {
        at_reserved(usage, bound)
    }

    fn check(req: &ExtractionRequest, _: &InferenceConfig) -> Result<(), String> {
        match validated_extraction(&req.body) {
            Ok(_) => Ok(()),
            Err(AppError::InvalidRequest { reason }) => Err(reason),
            Err(AppError::Platform(_)) => Ok(()),
            Err(other) => Err(other.client_message()),
        }
    }

    fn prepare<'a, A: ApiAuthentication + 'static>(
        svc: &'a PipelineServices<A>,
        principal: &'a Principal,
        group: ModelGroupId,
        req: ExtractionRequest,
    ) -> BoxFuture<'a, Result<Prepared<ExtractionRequest>, AppError>> {
        Box::pin(async move {
            validated_extraction(&req.body)?;
            prepare_media::<Self, A>(svc, principal, group, req, EndpointFamily::Extraction).await
        })
    }

    fn invoke<'a>(
        ports: &'a ProviderPorts,
        call: Call<'a, ExtractionRequest>,
    ) -> Option<CallResult<'a, ExtractionResponse, Never>> {
        ports.families.extraction.as_ref().map(|port| {
            let result: CallResult<'a, ExtractionResponse, Never> = Box::pin(async move {
                let (request, call) = recalled(call, ());
                let parsed = validated_extraction(&request.body).map_err(|_| client_fault())?;
                let (_, call) = recalled(call, ExtractionCall { request: parsed });
                let (mut response, usage) = port.extract(call).await?;
                if let Value::Object(fields) = &mut response.0 {
                    fields.insert("model".to_owned(), Value::String(request.model));
                }
                Ok(Outcome::Complete(response, metered(usage)))
            });
            result
        })
    }

    fn mock_response(
        _: &ExtractionRequest,
        model: &str,
        _: &MockControls,
        _: &str,
        _: u64,
    ) -> Result<ExtractionResponse, serde_json::Error> {
        Ok(ExtractionResponse(json!({
            "model": model,
            "answers": {},
            "truncated": false,
            "usage": { "input_tokens": 0, "output_tokens": 0 },
        })))
    }
}
