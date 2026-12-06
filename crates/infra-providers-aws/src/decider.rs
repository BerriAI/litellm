//! The decisions of `strands_decider`: a Strands agent hosted on Amazon Bedrock AgentCore, called
//! through `POST {endpoint}/runtimes/{runtime ARN}/invocations` in the SystemOne wire. The
//! reference (`litellm/llms/strands_decider/decisions/transformation.py`) takes the runtime ARN as
//! `api_base`; here it is the deployment parameter `runtime_arn` and nothing a request carries.
//!
//! The ARN is checked against a fixed shape (partition allowlist, region that belongs to the
//! partition, 12 digit account, `runtime/<name>`), its region must be the deployment's `region`
//! and the region of an official endpoint host, and the URL is built from the deployment's
//! endpoint, never from a client value. Requests are signed with SigV4 service `bedrock-agentcore`
//! under the deployment's own AWS identity, or carry the deployment's key as a bearer, as the
//! reference does for an `api_key`; an organization's deployment without a credential is refused
//! and its endpoint must be an official `bedrock-agentcore[-fips]` host. The session header is
//! built by the gateway (a fresh ULID based id per request, so callers never share runtime
//! session state, unless the operator pins one with the deployment's `agentcore_runtime_session_id`); the adapter reads no other client header, so a caller cannot set it, `host` or any
//! `x-amz-*` header. The runtime answers `{"error": {"code", "message"}, "answers": null}` for a
//! failure it reports itself: `bad_request` and `invalid_request` are the tenant's `BadRequest`,
//! `loading` is `Overloaded`, any other code is `Server`. A runtime reports no token usage, so
//! the call settles on the gateway's estimate unless the answer carries one.

use std::sync::Arc;

use bytes::Bytes;
use http::{HeaderName, HeaderValue, Method};
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{
    BilledUnits, PRICE_MISSING, Unboundable, UpperBound, price_upper_bound, require_prices,
};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::decisions::ir::IrResponse;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{Usage, UsageSource};
use litellm_infra_cloud_auth::aws::is_valid_region;
use litellm_infra_providers_core::adapter::BuildError;
use litellm_infra_providers_core::decisions::{
    IMAGE_TOKENS_BOUND, Wire as DecisionsWire, answer, request_body,
};
use litellm_ports::decisions::{DecisionsCall, DecisionsCaps, DecisionsProvider};
use litellm_ports::media::MediaBody;
use litellm_ports::provider::{
    Call, Capabilities, CostBoundProvider, DeploymentView, FamilyPorts, FrozenBody, FrozenRequest,
    ParamMatrix, Protocol, ProtocolSet, Provider, ProviderId, ProviderPorts, ResolvedCredentials,
    UnaryResult, UpstreamError, upstream_model_of,
};
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::Value;
use ulid::Ulid;

use crate::bound::fail;
use crate::transport::{Attempt, Host, Wire, encode_segment};
use crate::{BedrockAdapter, BedrockDeps, MAX_RESPONSE_BYTES, PARAM_REGION, PROVEN_ZERO, refused};

pub const PROVIDER_ID: &str = "strands_decider";
/// Deployment parameter: the AgentCore runtime ARN the decisions are sent to.
pub const PARAM_RUNTIME_ARN: &str = "runtime_arn";
/// Deployment parameter: the runtime session id; without it the id is derived from the ARN.
pub const PARAM_SESSION_ID: &str = "agentcore_runtime_session_id";
pub(crate) const SERVICE: &str = "bedrock-agentcore";
const JSON: &str = "application/json";
pub(crate) const SESSION_HEADER: &str = "x-amzn-bedrock-agentcore-runtime-session-id";
const SESSION_PREFIX: &str = "litellm-decider-";
/// AgentCore requires a runtime session id of at least 33 characters.
const MIN_SESSION_ID_BYTES: usize = 33;
const MAX_SESSION_ID_BYTES: usize = 256;
const MAX_RUNTIME_NAME_BYTES: usize = 128;
const MAX_ERROR_CODE_BYTES: usize = 64;
const PARTITIONS: [&str; 3] = ["aws", "aws-cn", "aws-us-gov"];
const ACCOUNT_DIGITS: usize = 12;
const RUNTIME_PREFIX: &str = "runtime/";

/// An AgentCore runtime ARN of a known shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RuntimeArn<'a> {
    pub(crate) arn: &'a str,
    pub(crate) partition: &'a str,
    pub(crate) region: &'a str,
}

fn region_belongs_to(partition: &str, region: &str) -> bool {
    let china = region.starts_with("cn-");
    let gov = region.starts_with("us-gov-");
    match partition {
        "aws-cn" => china,
        "aws-us-gov" => gov,
        _ => !china && !gov,
    }
}

impl<'a> RuntimeArn<'a> {
    /// `arn:<partition>:bedrock-agentcore:<region>:<12 digits>:runtime/<name>`.
    pub(crate) fn parse(arn: &'a str) -> Option<RuntimeArn<'a>> {
        let fields: Vec<&str> = arn.split(':').collect();
        let [prefix, partition, service, region, account, resource] = fields.as_slice() else {
            return None;
        };
        let name = resource.strip_prefix(RUNTIME_PREFIX)?;
        let valid = *prefix == "arn"
            && PARTITIONS.contains(partition)
            && *service == SERVICE
            && is_valid_region(region)
            && region_belongs_to(partition, region)
            && account.len() == ACCOUNT_DIGITS
            && account.bytes().all(|byte| byte.is_ascii_digit())
            && (1..=MAX_RUNTIME_NAME_BYTES).contains(&name.len())
            && name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-');
        valid.then_some(RuntimeArn {
            arn,
            partition,
            region,
        })
    }
}

/// The region of the runtime ARN `model` names, for the signing region of the AgentCore host.
pub(crate) fn runtime_arn_region(model: &str) -> Option<&str> {
    RuntimeArn::parse(model).map(|arn| arn.region)
}

pub(crate) fn misconfigured(
    deployment: &DeploymentView<'_>,
    reason: &'static str,
) -> UpstreamError {
    tracing::error!(
        deployment = %deployment.row.id,
        provider = %deployment.row.provider,
        reason,
        "agentcore_runtime_deployment_invalid"
    );
    refused(UpstreamErrorClass::Server)
}

/// The runtime the deployment names. Its ARN, `region` parameter and endpoint host must agree on
/// the region, and an official host must belong to the ARN's partition; a platform endpoint
/// override (a private endpoint) names no region and is taken as it is.
fn runtime_of<'a>(d: &DeploymentView<'a>) -> Result<RuntimeArn<'a>, UpstreamError> {
    let raw = d
        .provider_params
        .get(PARAM_RUNTIME_ARN)
        .ok_or_else(|| misconfigured(d, "runtime_arn_missing"))?;
    runtime_checked(d, raw)
}

/// The runtime `raw` names, checked against the deployment as [`runtime_of`] says.
pub(crate) fn runtime_checked<'a>(
    d: &DeploymentView<'_>,
    raw: &'a str,
) -> Result<RuntimeArn<'a>, UpstreamError> {
    let arn = RuntimeArn::parse(raw).ok_or_else(|| misconfigured(d, "runtime_arn_invalid"))?;
    if d.provider_params
        .get(PARAM_REGION)
        .is_some_and(|region| region != arn.region)
    {
        return Err(misconfigured(d, "region_differs_from_runtime_arn"));
    }
    if let Some(host) = d.base_url.host_str()
        && let Some(host_region) = Host::AgentCore.region_of(host)
    {
        if host_region != arn.region {
            return Err(misconfigured(d, "endpoint_region_differs_from_runtime_arn"));
        }
        if host.ends_with(".cn") != (arn.partition == "aws-cn") {
            return Err(misconfigured(
                d,
                "endpoint_partition_differs_from_runtime_arn",
            ));
        }
    }
    Ok(arn)
}

/// The runtime session id. Without the deployment parameter every request gets a fresh id, so
/// callers of one deployment never share runtime session state; a fixed session exists only when
/// the operator pins one with `agentcore_runtime_session_id` (opt-in, restricted to header safe
/// characters and AgentCore's length rule).
pub(crate) fn session_id(
    d: &DeploymentView<'_>,
    prefix: &str,
    fresh: Ulid,
) -> Result<String, UpstreamError> {
    let Some(configured) = d.provider_params.get(PARAM_SESSION_ID) else {
        return Ok(format!("{prefix}{fresh}"));
    };
    let valid = (MIN_SESSION_ID_BYTES..=MAX_SESSION_ID_BYTES).contains(&configured.len())
        && configured
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-');
    if !valid {
        return Err(misconfigured(d, "session_id_invalid"));
    }
    Ok(configured.clone())
}

#[derive(Deserialize)]
struct RuntimeReply {
    #[serde(default)]
    error: Option<RuntimeFault>,
    #[serde(default)]
    answers: Option<Value>,
}

#[derive(Deserialize)]
struct RuntimeFault {
    code: String,
}

/// The failure the runtime reports in an answer without `answers`, if the body is one.
fn runtime_failure(body: &[u8]) -> Option<UpstreamError> {
    let reply: RuntimeReply = serde_json::from_slice(body).ok()?;
    let fault = reply.error.filter(|_| reply.answers.is_none())?;
    let class = match fault.code.as_str() {
        "bad_request" | "invalid_request" => UpstreamErrorClass::BadRequest,
        "loading" => UpstreamErrorClass::Overloaded,
        _ => UpstreamErrorClass::Server,
    };
    let code_is_plain = fault.code.len() <= MAX_ERROR_CODE_BYTES
        && fault
            .code
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte == b'_');
    tracing::debug!(class = class.name(), "strands_decider_runtime_error");
    Some(UpstreamError {
        class,
        status: None,
        provider_code: code_is_plain.then_some(fault.code),
        retry_after: None,
        sent: true,
    })
}

/// The decisions adapter of a Strands agent on Bedrock AgentCore.
#[derive(Clone)]
pub struct DeciderAdapter {
    aws: BedrockAdapter,
}

impl DeciderAdapter {
    pub fn new(deps: BedrockDeps) -> Result<DeciderAdapter, BuildError> {
        Ok(DeciderAdapter {
            aws: BedrockAdapter::new(deps)?,
        })
    }

    pub fn ports(self) -> ProviderPorts {
        let adapter = Arc::new(self);
        ProviderPorts {
            chat: None,
            messages: None,
            responses: None,
            completions: None,
            embeddings: None,
            count_tokens: None,
            models: None,
            families: FamilyPorts {
                decisions: Some(Arc::clone(&adapter) as Arc<dyn DecisionsProvider>),
                ..FamilyPorts::default()
            },
            bound: adapter,
        }
    }

    async fn decide_call(
        &self,
        call: Call<'_, DecisionsCall>,
    ) -> Result<(IrResponse, Usage), UpstreamError> {
        let attempt = Attempt::of(&call).on(Host::AgentCore);
        let d: &DeploymentView<'_> = call.deployment;
        let arn = runtime_of(d)?;
        let session = session_id(d, SESSION_PREFIX, self.aws.deps.ids.ulid())?;
        let model = upstream_model_of(d.row, d.captured_model);
        let request = call.request.request;
        let body = request_body(DecisionsWire::SystemOne, &model, &request)?;
        let bytes = serde_json::to_vec(&body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        let url = format!(
            "{}/runtimes/{}/invocations",
            d.base_url.as_str().trim_end_matches('/'),
            encode_segment(arn.arn)
        );
        let session =
            HeaderValue::from_str(&session).map_err(|_| misconfigured(d, "session_id_invalid"))?;
        let wire = Wire {
            method: Method::POST,
            content_type: Some(JSON),
            accept: JSON,
            target: None,
            extra_headers: vec![(HeaderName::from_static(SESSION_HEADER), session)],
        };
        let out = self
            .aws
            .outbound_wire(&attempt, &url, SERVICE, arn.arn, Bytes::from(bytes), wire)
            .await?;
        let reply = self.aws.exchange(out, &attempt, MAX_RESPONSE_BYTES).await?;
        if let Some(failure) = runtime_failure(&reply) {
            return Err(failure);
        }
        answer(DecisionsWire::SystemOne, &reply, &request)
    }
}

impl Provider for DeciderAdapter {
    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        self.aws.credentials_for(key)
    }

    fn id(&self) -> ProviderId {
        ProviderId(PROVIDER_ID.to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        let native = ProtocolSet::EMPTY.with(Protocol::Decisions);
        Capabilities {
            native,
            params: ParamMatrix::default(),
            usage_source: native
                .iter()
                .map(|protocol| (protocol, UsageSource::Upstream))
                .collect(),
            max_batch: None,
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }

    fn proven_zero_statuses(&self, _: &DeploymentView<'_>) -> std::collections::BTreeSet<u16> {
        PROVEN_ZERO.into_iter().collect()
    }
}

impl DecisionsProvider for DeciderAdapter {
    /// A runtime is an agent of the deployment's own: it takes questions and state, no image,
    /// asset, audio or video, which are refused before anything is sent.
    fn caps(&self, _: &DeploymentView<'_>) -> DecisionsCaps {
        DecisionsCaps::default()
    }

    fn decide<'a>(&'a self, call: Call<'a, DecisionsCall>) -> UnaryResult<'a, IrResponse> {
        Box::pin(self.decide_call(call))
    }
}

impl CostBoundProvider for DeciderAdapter {
    /// The input is the counted request, the output the bound the questions fix, priced at the
    /// deployment's price; a model without a price is refused.
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        let model = upstream_model_of(d.row, d.captured_model);
        let entry = self
            .aws
            .deps
            .prices
            .model_for(price, d.row, &self.id(), &model, req.priced_at)
            .ok_or(fail("cost", PRICE_MISSING))?;
        let FrozenBody::Media(MediaBody::Decisions(call)) = &req.body else {
            return Err(fail("decisions", "protocol_not_served"));
        };
        let ctx = PricingContext {
            at: self.aws.deps.clock.now(),
            explicit_cache: false,
            price_version: *price,
        };
        // Ruling 118: every token unit the call bills is priced before the count is read.
        let billed = BilledUnits::of(&Usage::estimated())
            .input_tokens()
            .output_tokens();
        let billed = if call.request.input.images().is_empty() {
            billed
        } else {
            billed.image_in_tokens()
        };
        require_prices(
            &entry.lowered.prices,
            &entry.lowered.adjustments,
            &billed,
            &ctx,
        )?;
        let mut usage = Usage {
            requests: 1,
            ..Usage::estimated()
        };
        usage.input_uncached = req
            .input_tokens
            .ok_or(fail("input_tokens", "missing_input"))?;
        usage.image_in = u64::try_from(call.request.input.images().len())
            .unwrap_or(u64::MAX)
            .saturating_mul(IMAGE_TOKENS_BOUND);
        usage.output_text = call.request.output_token_bound();
        price_upper_bound(
            &entry.lowered.prices,
            &entry.lowered.adjustments,
            &usage,
            &ctx,
        )
    }
}
