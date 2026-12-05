//! The bidirectional stream of Bedrock Runtime (`InvokeModelWithBidirectionalStream`, HTTP/2
//! event stream) through the official `aws-sdk-bedrockruntime` client, used for this operation
//! only. The client is built per session from the gateway's resolved keys (static, or the role
//! assumed on top of them), never from the host's default chain: the credentials provider is the
//! one static `Credentials` value, so an organization's session can only sign as that
//! organization. Retries are off (a session is not replayable) and the endpoint is the
//! deployment's checked runtime endpoint. The SDK's HTTP client resolves names with the gateway's
//! `PolicyLookup`, so every address it dials passes the deployment's URL policy, as all other
//! egress does; a refused name fails the stream before any byte is sent. It connects directly,
//! never through the outbound proxy and never through a proxy of the environment.

use std::pin::Pin;
use std::task::{Context, Poll};

use aws_sdk_bedrockruntime::config::retry::RetryConfig;
use aws_sdk_bedrockruntime::config::{
    BehaviorVersion, Credentials, Region, StalledStreamProtectionConfig,
};
use aws_sdk_bedrockruntime::error::{ProvideErrorMetadata, SdkError};
use aws_sdk_bedrockruntime::primitives::Blob;
use aws_sdk_bedrockruntime::primitives::event_stream::EventStreamSender;
use aws_sdk_bedrockruntime::types::error::InvokeModelWithBidirectionalStreamInputError;
use aws_sdk_bedrockruntime::types::{
    BidirectionalInputPayloadPart, InvokeModelWithBidirectionalStreamInput,
    InvokeModelWithBidirectionalStreamOutput,
};
use aws_smithy_http_client::tls::{self, rustls_provider::CryptoMode};
use aws_smithy_runtime_api::client::dns::{DnsFuture, ResolveDns, ResolveDnsError};
use bytes::Bytes;
use futures_util::Stream;
use futures_util::future::BoxFuture;
use futures_util::stream::{self, BoxStream, StreamExt};
use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_http::PolicyLookup;
use litellm_infra_providers_core::error::classify;
use litellm_ports::provider::{AwsSessionKeys, UpstreamError};
use tokio::sync::mpsc::Receiver;
use url::Url;

use crate::{refused, sent_failure};

const PROVIDER_NAME: &str = "litellm-session-keys";

/// Where and as whom one bidirectional stream opens.
pub struct BidiTarget {
    pub endpoint: Url,
    pub region: String,
    pub model: String,
    pub keys: AwsSessionKeys,
    /// The deployment's URL policy over the gateway's resolver: the only way the stream's client
    /// resolves a name.
    pub lookup: PolicyLookup,
}

/// The upstream events of an open stream: each item is one JSON event payload.
pub type BidiEvents = BoxStream<'static, Result<Bytes, UpstreamError>>;

/// Opens a bidirectional stream; `input` yields the JSON event payloads to send, in order, and
/// ends when the session closes. It is bounded, so a session that outruns the upstream waits.
pub trait BidiTransport: Send + Sync {
    fn open(
        &self,
        target: BidiTarget,
        input: Receiver<Bytes>,
    ) -> BoxFuture<'static, Result<BidiEvents, UpstreamError>>;
}

/// The SDK transport.
pub struct SdkBidiTransport;

/// The client's input stream: the session's payloads as SDK chunks. A struct rather than an
/// `unfold`, because the SDK requires a `Sync` stream.
struct Input(Receiver<Bytes>);

impl Stream for Input {
    type Item = Result<
        InvokeModelWithBidirectionalStreamInput,
        InvokeModelWithBidirectionalStreamInputError,
    >;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.0.poll_recv(cx).map(|payload| {
            payload.map(|bytes| {
                Ok(InvokeModelWithBidirectionalStreamInput::Chunk(
                    BidirectionalInputPayloadPart::builder()
                        .bytes(Blob::new(bytes.to_vec()))
                        .build(),
                ))
            })
        })
    }
}

/// The HTTP status Bedrock documents for an error code of this operation.
fn status_of(code: Option<&str>) -> u16 {
    match code {
        Some("ValidationException") => 400,
        Some("AccessDeniedException") => 403,
        Some("ResourceNotFoundException") => 404,
        Some("ModelTimeoutException") => 408,
        Some("ModelErrorException" | "ModelStreamErrorException") => 424,
        Some(
            "ThrottlingException" | "ServiceQuotaExceededException" | "ModelNotReadyException",
        ) => 429,
        Some("ServiceUnavailableException") => 503,
        _ => 500,
    }
}

fn sdk_error<E: ProvideErrorMetadata, R>(error: &SdkError<E, R>, sent: bool) -> UpstreamError {
    let Some(service) = error.as_service_error() else {
        tracing::warn!(event = "bedrock_bidi_transport_failed", sent);
        return if sent {
            sent_failure(UpstreamErrorClass::Connection)
        } else {
            refused(UpstreamErrorClass::Connection)
        };
    };
    let code = service.code();
    let status = status_of(code);
    tracing::debug!(
        code = code.unwrap_or_default(),
        status,
        "bedrock_bidi_upstream_error"
    );
    UpstreamError {
        class: classify(status, code.unwrap_or_default().as_bytes(), &[]),
        status: Some(status),
        provider_code: code.map(str::to_owned),
        retry_after: None,
        sent: true,
    }
}

/// The SDK client's resolver: the gateway's policy-checked lookup. The connector dials only the
/// addresses this returns; a refused or failed name fails the connect, never falls back.
#[derive(Debug, Clone)]
struct PolicyDns(PolicyLookup);

impl ResolveDns for PolicyDns {
    fn resolve_dns<'a>(&'a self, name: &'a str) -> DnsFuture<'a> {
        let lookup = self.0.resolve(name);
        DnsFuture::new(async move {
            lookup.await.map_err(|error| {
                tracing::warn!(%error, "bedrock_bidi_address_refused");
                ResolveDnsError::new(error)
            })
        })
    }
}

fn client_of(target: &BidiTarget) -> aws_sdk_bedrockruntime::Client {
    let keys = &target.keys;
    let credentials = Credentials::new(
        keys.access_key_id.clone(),
        keys.secret_access_key.expose().to_owned(),
        keys.session_token
            .as_ref()
            .map(|token| token.expose().to_owned()),
        keys.expires_at,
        PROVIDER_NAME,
    );
    let http = aws_smithy_http_client::Builder::new()
        .tls_provider(tls::Provider::Rustls(CryptoMode::AwsLc))
        .build_with_resolver(PolicyDns(target.lookup.clone()));
    let config = aws_sdk_bedrockruntime::Config::builder()
        .http_client(http)
        .behavior_version(BehaviorVersion::latest())
        .region(Region::new(target.region.clone()))
        .endpoint_url(target.endpoint.as_str().trim_end_matches('/'))
        .credentials_provider(credentials)
        .retry_config(RetryConfig::disabled())
        .stalled_stream_protection(StalledStreamProtectionConfig::disabled())
        .build();
    aws_sdk_bedrockruntime::Client::from_conf(config)
}

impl BidiTransport for SdkBidiTransport {
    fn open(
        &self,
        target: BidiTarget,
        input: Receiver<Bytes>,
    ) -> BoxFuture<'static, Result<BidiEvents, UpstreamError>> {
        Box::pin(async move {
            let client = client_of(&target);
            let output = client
                .invoke_model_with_bidirectional_stream()
                .model_id(target.model)
                .body(EventStreamSender::from(Input(input)))
                .send()
                .await
                .map_err(|error| sdk_error(&error, false))?;
            let events = stream::unfold(Some(output.body), |receiver| async move {
                let mut receiver = receiver?;
                match receiver.recv().await {
                    Ok(Some(InvokeModelWithBidirectionalStreamOutput::Chunk(part))) => {
                        let bytes = part.bytes.map(Blob::into_inner).unwrap_or_default();
                        Some((Ok(Bytes::from(bytes)), Some(receiver)))
                    }
                    Ok(Some(_)) => {
                        tracing::debug!(event = "bedrock_bidi_unknown_output_dropped");
                        Some((Ok(Bytes::new()), Some(receiver)))
                    }
                    Ok(None) => None,
                    Err(error) => Some((Err(sdk_error(&error, true)), None)),
                }
            })
            .filter(|item| std::future::ready(!matches!(item, Ok(bytes) if bytes.is_empty())))
            .boxed();
            Ok(events)
        })
    }
}
