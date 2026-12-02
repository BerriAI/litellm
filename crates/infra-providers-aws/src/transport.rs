//! Sending a Bedrock request: the runtime endpoint of the deployment, the signing region, SigV4
//! or bearer authorization, failure classification and the deadlines of one attempt.

use std::time::{Instant, SystemTime};

use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::stream::BoxStream;
use http::header::{ACCEPT, CONTENT_TYPE};
use http::{HeaderMap, HeaderName, HeaderValue, Method};
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_infra_cloud_auth::aws::is_valid_region;
use litellm_infra_http::{HttpError, OutboundResponse};
use litellm_infra_providers_core::deadline::{attempt_deadline, complete_by, stream_by};
use litellm_infra_providers_core::error::{ErrorRule, classify, transport_error};
use litellm_infra_providers_core::retry_after::retry_after;
use litellm_infra_providers_core::stream::aws_event_frames;
use litellm_infra_providers_core::transport::{PodRoute, Transport};
use litellm_ports::provider::{
    Call, DeploymentView, ResolvedCredentials, StreamItem, UpstreamError,
};
use url::Url;

use crate::decider::runtime_arn_region;
use crate::event_stream::{Dialect, events};
use crate::{BedrockAdapter, refused};

/// The SigV4 service name of Bedrock Runtime.
pub const SERVICE: &str = "bedrock";
/// Deployment parameter: the AWS region requests are signed for.
pub const PARAM_REGION: &str = "region";
/// Largest non-streaming response body read.
pub const MAX_RESPONSE_BYTES: usize = 64 * 1024 * 1024;
/// Largest error body read for classification.
pub const MAX_ERROR_BYTES: usize = 64 * 1024;
const MAX_ERROR_TYPE_BYTES: usize = 128;
const JSON: &str = "application/json";
pub(crate) const ACCEPT_JSON: &str = JSON;
pub(crate) const ACCEPT_EVENT_STREAM: &str = "application/vnd.amazon.eventstream";
const ERROR_TYPE_HEADER: &str = "x-amzn-errortype";
const TARGET_HEADER: &str = "x-amz-target";
const INPUT_TOO_LONG: &str = "Input is too long";

/// What one attempt needs besides the request body.
pub(crate) struct Attempt<'a> {
    pub(crate) host: Host,
    pub(crate) deployment: &'a DeploymentView<'a>,
    pub(crate) credentials: &'a ResolvedCredentials,
    pub(crate) timeouts: Timeouts,
    pub(crate) request_budget: Instant,
    pub(crate) route: PodRoute<'a>,
}

impl<'a> Attempt<'a> {
    /// A call that is not an attempt of a request: default limits and no session.
    pub(crate) fn bare(
        deployment: &'a DeploymentView<'a>,
        credentials: &'a ResolvedCredentials,
    ) -> Attempt<'a> {
        let timeouts = Timeouts::default();
        Attempt {
            host: Host::BedrockRuntime,
            deployment,
            credentials,
            timeouts,
            request_budget: Instant::now()
                .checked_add(timeouts.total_non_stream)
                .unwrap_or_else(Instant::now),
            route: PodRoute {
                session: None,
                attempt_index: 0,
            },
        }
    }

    pub(crate) fn of<R>(call: &Call<'a, R>) -> Attempt<'a> {
        Attempt {
            host: Host::BedrockRuntime,
            deployment: call.deployment,
            credentials: call.credentials,
            timeouts: call.timeouts,
            request_budget: call.request_budget,
            route: PodRoute::of(call),
        }
    }

    /// The same attempt against the endpoint family of `host`.
    pub(crate) fn on(self, host: Host) -> Attempt<'a> {
        Attempt { host, ..self }
    }
}

/// The method and headers of a request besides its credentials.
pub(crate) struct Wire {
    pub(crate) method: Method,
    pub(crate) content_type: Option<&'static str>,
    pub(crate) accept: &'static str,
    /// The `x-amz-target` operation of a JSON-protocol service.
    pub(crate) target: Option<&'static str>,
    /// Headers the adapter sets before the request is signed, so the signature covers them.
    pub(crate) extra_headers: Vec<(HeaderName, HeaderValue)>,
}

pub(crate) struct Outbound {
    transport: Transport,
    request: http::Request<Bytes>,
}

/// The AWS service whose official hosts a deployment's endpoint may name. A request is signed
/// only for the host family of the service its adapter declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Host {
    BedrockRuntime,
    Polly,
    Textract,
    AgentCore,
    SageMaker,
}

impl Host {
    fn service_labels(self) -> [&'static str; 2] {
        match self {
            Host::BedrockRuntime => ["bedrock-runtime", "bedrock-runtime-fips"],
            Host::Polly => ["polly", "polly-fips"],
            Host::Textract => ["textract", "textract-fips"],
            Host::AgentCore => ["bedrock-agentcore", "bedrock-agentcore-fips"],
            Host::SageMaker => ["runtime", "runtime-fips"],
        }
    }

    /// The region of a `<service>[-fips].<region>.amazonaws.com[.cn]` host of this service.
    pub(crate) fn region_of(self, host: &str) -> Option<&str> {
        let mut labels = host.split('.');
        let service = labels.next()?;
        if !self.service_labels().contains(&service) {
            return None;
        }
        if self == Host::SageMaker {
            // The label after `runtime[-fips]` is `sagemaker`: `runtime.sagemaker.<region>`.
            labels.next().filter(|label| *label == "sagemaker")?;
        }
        let region = labels.next().filter(|region| is_valid_region(region))?;
        let rest: Vec<&str> = labels.collect();
        matches!(
            rest.as_slice(),
            ["amazonaws", "com"] | ["amazonaws", "com", "cn"]
        )
        .then_some(region)
    }
}

/// The region of an `arn:<partition>:bedrock:<region>:<account>:...` model id.
pub(crate) fn region_of_arn(model: &str) -> Option<&str> {
    let mut fields = model.split(':');
    (fields.next()? == "arn").then_some(())?;
    fields.next()?;
    (fields.next()? == "bedrock").then_some(())?;
    fields.next().filter(|region| !region.is_empty())
}

/// A platform deployment may override the runtime endpoint (D23, a gateway-wide private
/// endpoint or a replay upstream). An organization's deployment reaches only an official host of
/// `host`'s service over https, in the region it names, so its credentials and the request
/// never go to a host the tenant picked.
pub(crate) fn endpoint_allowed(d: &DeploymentView<'_>, host: Host) -> bool {
    if d.row.owner_org.is_none() {
        return true;
    }
    let url = d.base_url;
    let host_region = url.host_str().and_then(|name| host.region_of(name));
    url.scheme() == "https"
        && url.port().is_none()
        && url.username().is_empty()
        && url.password().is_none()
        && host_region.is_some()
        && d.provider_params
            .get(PARAM_REGION)
            .is_none_or(|region| Some(region.as_str()) == host_region)
}

/// The signing region: the deployment's `region`, else the endpoint host's, else the model ARN's.
pub(crate) fn region_of(d: &DeploymentView<'_>, model: &str) -> Option<String> {
    region_in(Host::BedrockRuntime, d, model)
}

/// `region_of` for the endpoint family of `host`.
pub(crate) fn region_in(host: Host, d: &DeploymentView<'_>, model: &str) -> Option<String> {
    d.provider_params
        .get(PARAM_REGION)
        .map(String::as_str)
        .or_else(|| d.base_url.host_str().and_then(|name| host.region_of(name)))
        .or_else(|| match host {
            Host::AgentCore => runtime_arn_region(model),
            Host::BedrockRuntime | Host::Polly | Host::Textract => region_of_arn(model),
            Host::SageMaker => None,
        })
        .filter(|region| is_valid_region(region))
        .map(str::to_owned)
}

pub(crate) use litellm_infra_cloud_auth::aws::encode_segment;

/// `{base}/model/{model}/{action}` with the model encoded as one path segment.
pub(crate) fn endpoint(base: &Url, model: &str, action: &str) -> String {
    let base = base.as_str().trim_end_matches('/');
    format!("{base}/model/{}/{action}", encode_segment(model))
}

/// The Agents for Amazon Bedrock runtime endpoint of the deployment's `bedrock-runtime` one, in
/// the same region and partition. An endpoint the platform overrode is used as is.
pub fn agent_runtime_url(base: &Url, action: &str) -> Result<String, UpstreamError> {
    let mut url = base.clone();
    if let Some(rest) = base
        .host_str()
        .and_then(|host| host.strip_prefix("bedrock-runtime"))
    {
        url.set_host(Some(&format!("bedrock-agent-runtime{rest}")))
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
    }
    Ok(format!("{}/{action}", url.as_str().trim_end_matches('/')))
}

fn error_rules() -> Vec<ErrorRule> {
    vec![
        ErrorRule {
            status: Some(400),
            body_contains: INPUT_TOO_LONG.to_owned(),
            class: UpstreamErrorClass::ContextWindow,
        },
        ErrorRule {
            status: Some(424),
            body_contains: String::new(),
            class: UpstreamErrorClass::Server,
        },
    ]
}

/// The error type Bedrock names in `x-amzn-errortype` (`ThrottlingException:http://...`).
fn provider_code(headers: &HeaderMap) -> Option<String> {
    let value = headers.get(ERROR_TYPE_HEADER)?.to_str().ok()?;
    let name = value.split(':').next()?;
    (!name.is_empty()
        && name.len() <= MAX_ERROR_TYPE_BYTES
        && name.bytes().all(|byte| byte.is_ascii_alphanumeric()))
    .then(|| name.to_owned())
}

fn after_send(err: &HttpError) -> UpstreamError {
    UpstreamError {
        sent: true,
        ..transport_error(err)
    }
}

impl BedrockAdapter {
    /// A signed (or bearer-authorized) POST of `body` to `action` of `model`.
    pub(crate) async fn outbound(
        &self,
        attempt: &Attempt<'_>,
        model: &str,
        action: &str,
        body: Bytes,
        accept: &'static str,
    ) -> Result<Outbound, UpstreamError> {
        let url = endpoint(attempt.deployment.base_url, model, action);
        self.outbound_to(attempt, &url, SERVICE, model, body, accept)
            .await
    }

    /// A signed (or bearer-authorized) POST of `body` to `url`, a URL derived from the
    /// deployment's endpoint. `model` names the ARN a signing region may come from.
    pub(crate) async fn outbound_to(
        &self,
        attempt: &Attempt<'_>,
        url: &str,
        service: &'static str,
        model: &str,
        body: Bytes,
        accept: &'static str,
    ) -> Result<Outbound, UpstreamError> {
        let call = Wire {
            method: Method::POST,
            content_type: Some(JSON),
            accept,
            target: None,
            extra_headers: Vec::new(),
        };
        self.outbound_wire(attempt, url, service, model, body, call)
            .await
    }

    /// A request of any method to `url` under the same endpoint and credential rules.
    pub(crate) async fn outbound_wire(
        &self,
        attempt: &Attempt<'_>,
        url: &str,
        service: &'static str,
        model: &str,
        body: Bytes,
        wire: Wire,
    ) -> Result<Outbound, UpstreamError> {
        if !endpoint_allowed(attempt.deployment, attempt.host) {
            tracing::error!(
                deployment = %attempt.deployment.row.id,
                host = ?attempt.host,
                "aws_endpoint_is_not_an_official_host_of_the_service"
            );
            return Err(refused(UpstreamErrorClass::Server));
        }
        let mut request = http::Request::builder()
            .method(wire.method)
            .uri(url)
            .body(body)
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        request
            .headers_mut()
            .insert(ACCEPT, HeaderValue::from_static(wire.accept));
        if let Some(content_type) = wire.content_type {
            request
                .headers_mut()
                .insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
        }
        if let Some(target) = wire.target {
            let target =
                HeaderValue::from_str(target).map_err(|_| refused(UpstreamErrorClass::Server))?;
            request
                .headers_mut()
                .insert(HeaderName::from_static(TARGET_HEADER), target);
        }
        for (name, value) in wire.extra_headers {
            request.headers_mut().insert(name, value);
        }
        self.authorize(&mut request, attempt, service, model)
            .await?;
        let transport = Transport::new(
            self.deps.http.clone(),
            self.deps.global_policy.clone(),
            attempt.deployment,
            attempt.route,
        )?;
        Ok(Outbound { transport, request })
    }

    async fn authorize(
        &self,
        request: &mut http::Request<Bytes>,
        attempt: &Attempt<'_>,
        service: &str,
        model: &str,
    ) -> Result<(), UpstreamError> {
        match attempt.credentials {
            ResolvedCredentials::None if attempt.deployment.row.owner_org.is_some() => {
                tracing::error!(
                    deployment = %attempt.deployment.row.id,
                    "bedrock_organization_deployment_without_credentials"
                );
                Err(refused(UpstreamErrorClass::Auth))
            }
            ResolvedCredentials::None => Ok(()),
            ResolvedCredentials::Header { name, value } => {
                let mut value = HeaderValue::from_str(value.expose())
                    .map_err(|_| refused(UpstreamErrorClass::Auth))?;
                value.set_sensitive(true);
                request.headers_mut().insert(name.clone(), value);
                Ok(())
            }
            ResolvedCredentials::AwsSigV4(signer) => {
                let region =
                    region_in(attempt.host, attempt.deployment, model).ok_or_else(|| {
                        tracing::error!(
                            deployment = %attempt.deployment.row.id,
                            "bedrock_region_unresolved"
                        );
                        refused(UpstreamErrorClass::Server)
                    })?;
                let at = SystemTime::from(self.deps.clock.now());
                signer
                    .sign(request, service, &region, at)
                    .await
                    .map_err(|error| {
                        tracing::error!(%error, "bedrock_signing_failed");
                        refused(UpstreamErrorClass::Auth)
                    })
            }
            _ => Err(refused(UpstreamErrorClass::Auth)),
        }
    }

    /// The response when its status is 2xx, else its classified failure.
    async fn success(&self, response: OutboundResponse) -> Result<OutboundResponse, UpstreamError> {
        if response.status.is_success() {
            return Ok(response);
        }
        let status = response.status.as_u16();
        let headers = response.headers.clone();
        let body = response
            .bytes_limited(MAX_ERROR_BYTES)
            .await
            .unwrap_or_default();
        let class = classify(status, &body, &error_rules());
        tracing::debug!(status, class = class.name(), "bedrock_upstream_error");
        Err(UpstreamError {
            class,
            status: Some(status),
            provider_code: provider_code(&headers),
            retry_after: retry_after(&headers, &["retry-after"], self.deps.clock.now()),
            sent: true,
        })
    }

    /// One non-streaming exchange within `total_non_stream`: the body of a 2xx response.
    pub(crate) async fn exchange(
        &self,
        out: Outbound,
        attempt: &Attempt<'_>,
        max_bytes: usize,
    ) -> Result<Bytes, UpstreamError> {
        self.exchange_with_headers(out, attempt, max_bytes)
            .await
            .map(|(_, body)| body)
    }

    /// Like `exchange`, with the response headers.
    pub(crate) async fn exchange_with_headers(
        &self,
        out: Outbound,
        attempt: &Attempt<'_>,
        max_bytes: usize,
    ) -> Result<(HeaderMap, Bytes), UpstreamError> {
        let timeouts = attempt.timeouts;
        let deadline = attempt_deadline(
            Instant::now(),
            timeouts.total_non_stream,
            attempt.request_budget,
        );
        let exchange = async {
            let sent = out.transport.send(out.request, &timeouts).await?;
            let response = self.success(sent.response).await?;
            let headers = response.headers.clone();
            let body = response
                .bytes_limited(max_bytes)
                .await
                .map_err(|err| after_send(&err))?;
            Ok((headers, body))
        };
        complete_by(exchange, deadline).await
    }

    /// The items of an event-stream response: the stream opens within `ttft`, the first content
    /// item arrives by it and every later item within `idle`.
    pub(crate) async fn open_stream<D: Dialect>(
        &self,
        out: Outbound,
        attempt: &Attempt<'_>,
        dialect: D,
    ) -> Result<BoxStream<'static, Result<StreamItem<D::Chunk>, UpstreamError>>, UpstreamError>
    {
        let timeouts = attempt.timeouts;
        let first_by = attempt_deadline(Instant::now(), timeouts.ttft, attempt.request_budget);
        let opened = async {
            let sent = out.transport.send(out.request, &timeouts).await?;
            self.success(sent.response).await
        };
        let response = complete_by(opened, first_by).await?;
        let frames = aws_event_frames(response.into_stream()).boxed();
        Ok(stream_by(
            events(frames, dialect),
            first_by,
            timeouts.idle,
            |item| matches!(item, StreamItem::Event(chunk) if D::carries_content(chunk)),
        )
        .boxed())
    }
}
