//! Bedrock Responses (design §7.4.2 E-P5T21-3): the OpenAI Responses API of the `bedrock-runtime`
//! endpoint at `/openai/v1/responses`. The request, response, stream, usage and cost bound are
//! the shared engine's (`specs/bedrock_responses.toml`), this module only addresses the call: the
//! base URL is composed below the deployment's runtime endpoint after the same host check every
//! Bedrock call passes, and only a Bedrock API key goes upstream (the engine carries header
//! credentials, so a SigV4 deployment is refused).

use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_providers_core::adapter::{BuildError, CompatAdapter, CompatDeps, build_builtin};
use litellm_infra_providers_core::quirks::QuirkRegistry;
use litellm_ports::provider::{
    Call, CallResult, DeploymentView, ResponsesProvider, upstream_model_of,
};
use litellm_protocol::responses;
use url::Url;

use crate::transport::{Host, endpoint_allowed};
use crate::{BedrockAdapter, BedrockDeps, refused};

const SPEC: &str = include_str!("../specs/bedrock_responses.toml");
const ROUTE: &str = "/openai/v1";
const OPENAI_PREFIX: &str = "openai.";
const OPEN_WEIGHTS: &str = "openai.gpt-oss";

static NO_QUIRKS: QuirkRegistry = phf::phf_map! {};

/// The OpenAI models of the runtime endpoint, named by a model id or a geographic or global
/// inference profile (`us.openai.gpt-5.6-sol`). The open-weight GPT OSS models are not served
/// there.
pub(crate) fn serves(model: &str) -> bool {
    let id = if model.starts_with(OPENAI_PREFIX) {
        model
    } else {
        model.split_once('.').map_or("", |(_, rest)| rest)
    };
    id.starts_with(OPENAI_PREFIX) && !id.starts_with(OPEN_WEIGHTS)
}

pub(crate) fn build(deps: &BedrockDeps) -> Result<CompatAdapter, BuildError> {
    let compat = CompatDeps {
        http: deps.http.clone(),
        global_policy: deps.global_policy.clone(),
        quirks: &NO_QUIRKS,
        prices: std::sync::Arc::clone(&deps.prices),
        clock: std::sync::Arc::clone(&deps.clock),
        estimate_margin_permille: deps.estimate_margin_permille,
        ids: std::sync::Arc::clone(&deps.ids),
    };
    build_builtin(SPEC, &[], &compat, &NO_QUIRKS)
}

fn base_of(runtime: &Url) -> Result<Url, litellm_ports::provider::UpstreamError> {
    Url::parse(&format!(
        "{}{ROUTE}",
        runtime.as_str().trim_end_matches('/')
    ))
    .map_err(|_| refused(UpstreamErrorClass::Server))
}

impl ResponsesProvider for BedrockAdapter {
    fn responses<'a>(
        &'a self,
        call: Call<'a, responses::Request>,
    ) -> CallResult<'a, responses::Response, responses::StreamEvent> {
        Box::pin(async move {
            let d = call.deployment;
            if !serves(&upstream_model_of(d.row, d.captured_model)) {
                return Err(refused(UpstreamErrorClass::BadRequest));
            }
            if !endpoint_allowed(d, Host::BedrockRuntime) {
                tracing::error!(
                    deployment = %d.row.id,
                    "bedrock_endpoint_is_not_an_aws_runtime_host"
                );
                return Err(refused(UpstreamErrorClass::Server));
            }
            let base = base_of(d.base_url)?;
            let view = DeploymentView {
                base_url: &base,
                ..*d
            };
            self.responses
                .responses(Call {
                    deployment: &view,
                    ..call
                })
                .await
        })
    }
}
