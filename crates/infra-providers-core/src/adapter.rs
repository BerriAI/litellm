//! `CompatAdapter`: the provider of one OpenAI-compatible spec (§7.4). The request direction is
//! the spec's parameter matrix (`params::apply`), the protocol's gateway fields (streamed usage,
//! `store = false`), then the spec's quirk hook, after which the parameter and output-cap
//! invariants are checked again (§7.4.4). The response direction parses the OpenAI or Anthropic
//! shape generically and normalizes usage with the protocol's mapping (§6.4); hooks may rewrite
//! responses and chunks. Every request goes through `Transport` (§8.14).

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Instant;

use crate::deadline::{attempt_deadline, complete_by, stream_by};
use crate::error::{classify, transport_error};
use crate::form::MAX_UPLOAD_BYTES;
use crate::retry_after::retry_after;
use crate::stream::{Frame, ndjson_frames, sse_frames};
use crate::transport::{Outgoing, PodRoute, Transport};
use bytes::Bytes;
use futures_util::future::BoxFuture;
use futures_util::stream::{self, BoxStream};
use futures_util::{Stream, StreamExt};
use http::header::{ACCEPT, CONTENT_TYPE};
use http::{HeaderMap, HeaderName, HeaderValue, Method};
use litellm_domain::router::policy::Endpoint;
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::usage::normalize::{
    AnthropicUsage, DeepSeekUsage, OpenAiChatUsage, OpenAiResponsesUsage, UsageError, UsageMapping,
    XaiChatUsage, XaiResponsesUsage,
};
use litellm_domain::usage::{ServiceTier, Usage, UsageSource};
use litellm_infra_http::{HttpClients, OutboundResponse, UploadBody, UploadSource, UrlPolicy};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::decisions::{DecisionsProvider, ExtractionProvider};
use litellm_ports::provider::{
    AudioProvider, BatchesProvider, BetaPlacements, Call, CallResult, Capabilities, ChatProvider,
    CompletionProvider, CostBoundProvider, CountTokensProvider, DeploymentView, EmbeddingsProvider,
    FamilyPorts, FilesProvider, FrozenBody, FrozenRequest, ImagesProvider, ListedModel,
    MessagesProvider, ModelFlags, ModelListingProvider, ModerationsProvider, OcrProvider, Outcome,
    ParamMatrix, PriceLookup, Protocol, Provider, ProviderId, ProviderPorts, RerankProvider,
    ResolvedCredentials, ResponsesProvider, StreamItem, UpstreamError, VideoProvider,
};
use litellm_ports::search::SearchProvider;
use litellm_protocol::{
    Extra, Nullable, chat, completions, embeddings, messages, models, responses,
};
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::value::RawValue;
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;
use url::Url;

use crate::bound::{CapTrust, Exposure, SpecCostBound};
use crate::params::{self, ContentRefused, ParamShape, ParamTarget};
use crate::quirks::{
    BusinessFailure, ChunkAction, CompatQuirks, QuirkCx, QuirkRegistry, UpstreamChunk,
    UpstreamRequest, UpstreamResponse,
};
use crate::spec::{
    AuthKind, ContentMode, EmbeddingsInputSpec, KEY_PLACEHOLDER, ModelListingKind, ProtocolsSpec,
    SpecProtocol, SpecService, StreamFormat, StreamUsage, UnreadableUsageSpec, UsageSourceSpec,
    ValidatedSpec, model_of,
};

/// Largest successful non-streaming response body read.
pub const MAX_RESPONSE_BYTES: usize = 64 * 1024 * 1024;
/// Largest error body read for classification.
pub const MAX_ERROR_BYTES: usize = 64 * 1024;
const DEFAULT_DONE_MARKER: &str = "[DONE]";
const DEFAULT_RETRY_AFTER: &str = "retry-after";
pub(crate) const JSON: &str = "application/json";
const EVENT_STREAM: &str = "text/event-stream";
pub(crate) const ANY_CONTENT: &str = "*/*";
const COUNT_TOKENS_QUIRK: &str = "count_tokens";
const MEDIA_GATE: &str = "compat";

/// The payload of a service call: JSON, or a multipart form with its `Content-Type`.
pub(crate) enum ServiceBody {
    Json(Bytes),
    Raw {
        content_type: HeaderValue,
        body: Bytes,
        headers: Vec<(HeaderName, HeaderValue)>,
    },
    Upload {
        content_type: HeaderValue,
        source: UploadSource,
        cancel: CancellationToken,
    },
    Empty,
}

/// What every adapter of one gateway shares.
#[derive(Clone)]
pub struct CompatDeps {
    pub http: HttpClients,
    /// The URL policy of gateway-wide deployments (E-T5-1 ⑦).
    pub global_policy: UrlPolicy,
    pub quirks: &'static QuirkRegistry,
    pub prices: Arc<dyn PriceLookup>,
    pub clock: Arc<dyn Clock>,
    /// `cost_bound.estimate_margin_permille` (E-T10-1 ①).
    pub estimate_margin_permille: u32,
    /// Makes the boundary of a multipart request.
    pub ids: Arc<dyn IdGen>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("spec `{spec}` names quirk hook `{quirk}`, which is not registered")]
pub struct UnregisteredQuirk {
    pub spec: String,
    pub quirk: String,
}

#[derive(Clone)]
pub struct CompatAdapter {
    pub(crate) http: HttpClients,
    pub(crate) global_policy: UrlPolicy,
    clock: Arc<dyn Clock>,
    pub(crate) ids: Arc<dyn IdGen>,
    bound: SpecCostBound,
    upstream: Upstream,
    betas: Option<BetaGate>,
}

/// The beta header catalog a Messages call to a hosted Claude is placed by, and the provider
/// whose column it reads (design §8.23.19).
#[derive(Clone)]
struct BetaGate {
    provider: &'static str,
    catalog: Arc<dyn BetaPlacements>,
}

/// The parts of the adapter a response stream keeps after the call returns.
#[derive(Clone)]
struct Upstream {
    spec: Arc<ValidatedSpec>,
    hook: Option<&'static dyn CompatQuirks>,
}

impl CompatAdapter {
    pub fn new(
        deps: CompatDeps,
        spec: Arc<ValidatedSpec>,
    ) -> Result<CompatAdapter, UnregisteredQuirk> {
        let hook = match &spec.spec().quirks {
            None => None,
            Some(id) => Some(
                *deps
                    .quirks
                    .get(id.as_str())
                    .ok_or_else(|| UnregisteredQuirk {
                        spec: spec.spec().id.clone(),
                        quirk: id.clone(),
                    })?,
            ),
        };
        let bound = SpecCostBound::new(
            Arc::clone(&spec),
            deps.prices,
            Arc::clone(&deps.clock),
            deps.estimate_margin_permille,
        );
        Ok(CompatAdapter {
            http: deps.http,
            global_policy: deps.global_policy,
            clock: deps.clock,
            ids: deps.ids,
            bound,
            upstream: Upstream { spec, hook },
            betas: None,
        })
    }

    /// This adapter's cost bound reading `trust` before it trusts the spec's enforced output cap
    /// (an appended spec, whose attestation can be flagged breached while the adapter runs).
    pub fn with_cap_trust(mut self, trust: Arc<dyn CapTrust>) -> CompatAdapter {
        self.bound = self.bound.with_cap_trust(trust);
        self
    }

    /// This adapter sending the `anthropic-beta` header of its Messages calls as `catalog` places
    /// the requested betas for `provider`; without a catalog attached no beta is sent.
    pub fn with_betas(
        mut self,
        provider: &'static str,
        catalog: Arc<dyn BetaPlacements>,
    ) -> CompatAdapter {
        self.betas = Some(BetaGate { provider, catalog });
        self
    }

    /// The `anthropic-beta` header of a Messages call, `None` when the adapter has no catalog or
    /// the catalog places no requested beta in the header.
    fn beta_header<W: Wire>(&self, call: &Call<'_, W>) -> Option<HeaderValue> {
        let gate = self.betas.as_ref()?;
        if W::PROTOCOL.protocol() != Protocol::Messages {
            return None;
        }
        let requested = crate::betas::requested(
            call.deployment,
            call.client_headers.anthropic_beta.as_deref(),
        );
        crate::betas::place(&*gate.catalog, gate.provider, &requested).header_value()
    }

    pub fn spec(&self) -> &Arc<ValidatedSpec> {
        &self.upstream.spec
    }

    /// The ports of every protocol the spec declares, model listing when it has one.
    pub fn ports(self) -> ProviderPorts {
        let declared = self
            .upstream
            .spec
            .spec()
            .protocols
            .declared()
            .collect::<BTreeSet<_>>();
        let listing =
            self.upstream.spec.spec().model_listing.kind == ModelListingKind::OpenaiModels;
        let counts = self
            .upstream
            .spec
            .spec()
            .endpoint
            .paths
            .count_tokens
            .is_some();
        let serves = self.upstream.spec.services();
        let declared_services: BTreeSet<SpecService> =
            self.upstream.spec.spec().services.keys().copied().collect();
        let adapter = Arc::new(self);
        let has = |p: SpecProtocol| declared.contains(&p);
        let serving = |protocols: &[Protocol]| protocols.iter().any(|p| serves.contains(*p));
        let declares = |service: SpecService| declared_services.contains(&service);
        ProviderPorts {
            chat: has(SpecProtocol::Chat).then(|| Arc::clone(&adapter) as Arc<dyn ChatProvider>),
            messages: has(SpecProtocol::Messages)
                .then(|| Arc::clone(&adapter) as Arc<dyn MessagesProvider>),
            responses: has(SpecProtocol::Responses)
                .then(|| Arc::clone(&adapter) as Arc<dyn ResponsesProvider>),
            completions: has(SpecProtocol::TextCompletion)
                .then(|| Arc::clone(&adapter) as Arc<dyn CompletionProvider>),
            embeddings: has(SpecProtocol::Embeddings)
                .then(|| Arc::clone(&adapter) as Arc<dyn EmbeddingsProvider>),
            count_tokens: (has(SpecProtocol::Messages) && counts)
                .then(|| Arc::clone(&adapter) as Arc<dyn CountTokensProvider>),
            models: listing.then(|| Arc::clone(&adapter) as Arc<dyn ModelListingProvider>),
            families: FamilyPorts {
                images: serving(&[
                    Protocol::ImageGeneration,
                    Protocol::ImageEdit,
                    Protocol::ImageVariation,
                ])
                .then(|| Arc::clone(&adapter) as Arc<dyn ImagesProvider>),
                audio: serving(&[Protocol::Transcription, Protocol::Speech])
                    .then(|| Arc::clone(&adapter) as Arc<dyn AudioProvider>),
                moderations: serving(&[Protocol::Moderations])
                    .then(|| Arc::clone(&adapter) as Arc<dyn ModerationsProvider>),
                rerank: serving(&[Protocol::Rerank])
                    .then(|| Arc::clone(&adapter) as Arc<dyn RerankProvider>),
                ocr: serving(&[Protocol::Ocr])
                    .then(|| Arc::clone(&adapter) as Arc<dyn OcrProvider>),
                files: declares(SpecService::Files)
                    .then(|| Arc::clone(&adapter) as Arc<dyn FilesProvider>),
                video: declares(SpecService::VideoCreate)
                    .then(|| Arc::clone(&adapter) as Arc<dyn VideoProvider>),
                batches: declares(SpecService::Batches)
                    .then(|| Arc::clone(&adapter) as Arc<dyn BatchesProvider>),
                search: declares(SpecService::Search)
                    .then(|| Arc::clone(&adapter) as Arc<dyn SearchProvider>),
                decisions: serving(&[Protocol::Decisions])
                    .then(|| Arc::clone(&adapter) as Arc<dyn DecisionsProvider>),
                extraction: serving(&[Protocol::Extraction])
                    .then(|| Arc::clone(&adapter) as Arc<dyn ExtractionProvider>),
                ..FamilyPorts::default()
            },
            bound: adapter,
        }
    }

    /// Builds the upstream request of one call: everything up to the bytes on the wire.
    fn outbound<W: Wire>(
        &self,
        mut req: W,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        route: PodRoute<'_>,
    ) -> Result<Outbound, UpstreamError> {
        let spec = &self.upstream.spec;
        let model = model_of(d).into_owned();
        if !spec.endpoints_for(&model).contains(W::PROTOCOL.protocol()) {
            return Err(refused(UpstreamErrorClass::BadRequest));
        }
        let media = req
            .client_media()
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        crate::media::check_media(MEDIA_GATE, &media).map_err(|err| {
            tracing::debug!(reason = %err.reason, "compat_client_media_refused");
            refused(UpstreamErrorClass::BadRequest)
        })?;
        let unsafe_narrowing = spec.deployment_errors(&d.row.params);
        if !unsafe_narrowing.is_empty() {
            tracing::error!(deployment = %d.row.id, errors = ?unsafe_narrowing, "compat_deployment_removes_output_cap");
            return Err(refused(UpstreamErrorClass::Server));
        }
        let base = spec.base_url(d.base_url).map_err(|_| {
            tracing::error!(deployment = %d.row.id, spec = %spec.spec().id, "compat_base_url_override_refused");
            refused(UpstreamErrorClass::Server)
        })?;
        model.clone_into(req.model_mut());
        let flags = spec.flags_of(d.flags);
        let matrix = spec.param_matrix(W::PROTOCOL, &model, &d.row.params, flags);
        let policy = d.row.params.unsupported_params;
        let report = params::apply(
            spec,
            &model,
            &mut req,
            &d.row.params,
            &matrix,
            policy,
            flags,
        )
        .map_err(|err| {
            tracing::debug!(parameter = %err.name, "compat_unsupported_parameter_refused");
            refused(UpstreamErrorClass::BadRequest)
        })?;
        req.gateway_fields(&spec.spec().protocols);
        let mode = spec
            .spec()
            .params
            .table(W::PROTOCOL)
            .and_then(|table| table.content);
        req.apply_content(mode)
            .map_err(|_| refused(UpstreamErrorClass::BadRequest))?;
        let cx = QuirkCx {
            spec,
            protocol: W::PROTOCOL.protocol(),
            model: &model,
            flags,
        };
        let (req, hook_headers) = self.upstream.rewrite(&cx, req, &matrix)?;
        let mut url = self.upstream.url(
            &cx,
            spec.spec().endpoint.paths.path(W::PROTOCOL),
            base,
            &d.row.endpoint,
        );
        let streaming = req.streaming();
        let mut report = report;
        report.renamed.extend(self.upstream.wire_renames(&cx));
        let body = params::to_upstream_json(&req, &report)
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        let mut headers = hook_headers;
        headers.insert(CONTENT_TYPE, HeaderValue::from_static(JSON));
        let accept = if streaming { EVENT_STREAM } else { JSON };
        headers.insert(ACCEPT, HeaderValue::from_static(accept));
        self.authorize(&mut headers, &mut url, credentials, Some(W::PROTOCOL))?;
        let request = build(Method::POST, &url, headers, Bytes::from(body))?;
        let transport = Transport::new(self.http.clone(), self.global_policy.clone(), d, route)?;
        Ok(Outbound {
            transport,
            request: request.into(),
            model,
            flags,
            streaming,
        })
    }

    /// The upstream request of one service call: the spec's declared path, its auth and the
    /// payload the service implementation built.
    pub(crate) fn service_outbound(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        route: PodRoute<'_>,
        service: SpecService,
        body: ServiceBody,
        streaming: bool,
    ) -> Result<Outbound, UpstreamError> {
        let accept = match (streaming, service) {
            (true, _) => EVENT_STREAM,
            (false, SpecService::AudioSpeech) => ANY_CONTENT,
            (false, _) => JSON,
        };
        let model = model_of(d);
        let segments = self
            .native(service)?
            .map_or_else(Vec::new, |native| native.model_segments(&model));
        let segments: Vec<&str> = segments.iter().map(String::as_str).collect();
        let target = ResourceRequest {
            method: Method::POST,
            path: ResourcePath::Under(&segments),
            query: &[],
            accept,
            streaming,
        };
        self.resource_outbound(d, credentials, route, service, &target, body)
    }

    /// The upstream request of one resource call: `target` below the service's declared path,
    /// or its declared content path with the upstream's own id as one escaped segment.
    pub(crate) fn resource_outbound(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        route: PodRoute<'_>,
        service: SpecService,
        target: &ResourceRequest<'_>,
        body: ServiceBody,
    ) -> Result<Outbound, UpstreamError> {
        let streaming = target.streaming;
        let spec = &self.upstream.spec;
        let declared = spec
            .spec()
            .services
            .get(&service)
            .ok_or_else(|| refused(UpstreamErrorClass::BadRequest))?;
        if streaming && !declared.stream {
            return Err(refused(UpstreamErrorClass::BadRequest));
        }
        let path = service
            .path(&spec.spec().endpoint.paths)
            .ok_or_else(|| self.unserved_error(service))?;
        let base = spec.base_url(d.base_url).map_err(|_| {
            tracing::error!(deployment = %d.row.id, spec = %spec.spec().id, "compat_base_url_override_refused");
            refused(UpstreamErrorClass::Server)
        })?;
        let base = &server_root(service, base);
        let mut url = if let ResourcePath::Vendor(vendor) = target.path {
            own_origin(vendor, base)?
        } else {
            let (below_service, segments) =
                target.path.resolve(declared.content_path.as_deref())?;
            let mut url = self
                .upstream
                .join(if below_service { path } else { "" }, base);
            url.path_segments_mut()
                .map_err(|()| refused(UpstreamErrorClass::Server))?
                .pop_if_empty()
                .extend(segments);
            if !target.query.is_empty() {
                url.query_pairs_mut().extend_pairs(target.query);
            }
            url
        };
        let mut headers = HeaderMap::new();
        headers.insert(ACCEPT, HeaderValue::from_static(target.accept));
        match &body {
            ServiceBody::Json(_) => {
                headers.insert(CONTENT_TYPE, HeaderValue::from_static(JSON));
            }
            ServiceBody::Upload { content_type, .. } => {
                headers.insert(CONTENT_TYPE, content_type.clone());
            }
            ServiceBody::Raw {
                content_type,
                headers: extra,
                ..
            } => {
                headers.insert(CONTENT_TYPE, content_type.clone());
                headers.extend(extra.iter().cloned());
            }
            ServiceBody::Empty => {}
        }
        self.authorize(&mut headers, &mut url, credentials, None)?;
        let method = target.method.clone();
        let request = match body {
            ServiceBody::Json(bytes) | ServiceBody::Raw { body: bytes, .. } => {
                Outgoing::from(build(method, &url, headers, bytes)?)
            }
            ServiceBody::Empty => Outgoing::from(build(method, &url, headers, Bytes::new())?),
            ServiceBody::Upload { source, cancel, .. } => {
                let upload = UploadBody::new(source, MAX_UPLOAD_BYTES as u64, cancel);
                Outgoing::from(build(method, &url, headers, upload)?)
            }
        };
        let transport = Transport::new(self.http.clone(), self.global_policy.clone(), d, route)?;
        Ok(Outbound {
            transport,
            request,
            model: model_of(d).into_owned(),
            flags: self.upstream.spec.flags_of(d.flags),
            streaming,
        })
    }

    /// The credentials of `key` as the spec sends them on `protocol` (`[auth]` or `[auth.<protocol>]`:
    /// header or query name, `{key}` format); `None` when the spec names no valid header.
    pub fn credentials_for(
        &self,
        protocol: Option<SpecProtocol>,
        key: &SecretValue,
    ) -> Option<ResolvedCredentials> {
        let auth = self.upstream.spec.spec().auth.effective(protocol);
        let value = || SecretValue::new(auth.format.replace(KEY_PLACEHOLDER, key.expose()));
        match auth.kind {
            AuthKind::None => Some(ResolvedCredentials::None),
            AuthKind::Header => Some(ResolvedCredentials::Header {
                name: HeaderName::from_bytes(auth.header?.as_bytes()).ok()?,
                value: value(),
            }),
            AuthKind::Query => Some(ResolvedCredentials::Query {
                name: auth.header?.to_owned(),
                value: value(),
            }),
        }
    }

    /// The protocol's static headers and the call's credentials; a spec with auth refuses a call
    /// without them unless its auth is optional.
    fn authorize(
        &self,
        headers: &mut HeaderMap,
        url: &mut Url,
        credentials: &ResolvedCredentials,
        protocol: Option<SpecProtocol>,
    ) -> Result<(), UpstreamError> {
        let auth = self.upstream.spec.spec().auth.effective(protocol);
        for (name, value) in auth.static_headers.into_iter().flatten().flatten() {
            let name = HeaderName::from_bytes(name.as_bytes())
                .map_err(|_| refused(UpstreamErrorClass::Server))?;
            let value =
                HeaderValue::from_str(value).map_err(|_| refused(UpstreamErrorClass::Server))?;
            headers.insert(name, value);
        }
        match (credentials, auth.kind) {
            (_, AuthKind::None) => {}
            (ResolvedCredentials::Header { name, value }, AuthKind::Header) => {
                let mut value = HeaderValue::from_str(value.expose())
                    .map_err(|_| refused(UpstreamErrorClass::Auth))?;
                value.set_sensitive(true);
                headers.insert(name.clone(), value);
            }
            (ResolvedCredentials::Query { name, value }, AuthKind::Query) => {
                url.query_pairs_mut().append_pair(name, value.expose());
            }
            (ResolvedCredentials::None, _) if auth.optional => {}
            _ => return Err(refused(UpstreamErrorClass::Auth)),
        }
        Ok(())
    }

    /// One non-streaming exchange within `total_non_stream`: the body of a 2xx response.
    pub(crate) async fn exchange(
        &self,
        out: Outbound,
        protocol: Option<Protocol>,
        timeouts: &Timeouts,
        budget: Instant,
    ) -> Result<Bytes, UpstreamError> {
        let deadline = attempt_deadline(Instant::now(), timeouts.total_non_stream, budget);
        let attempt = async {
            let sent = out.transport.send(out.request, timeouts).await?;
            let response = self
                .success(sent.response, protocol, &out.model, out.flags)
                .await?;
            response
                .bytes_limited(MAX_RESPONSE_BYTES)
                .await
                .map_err(|err| after_send(&err))
        };
        complete_by(attempt, deadline).await
    }

    /// The response when its status is 2xx, else its classified failure.
    pub(crate) async fn success(
        &self,
        response: OutboundResponse,
        protocol: Option<Protocol>,
        model: &str,
        flags: ModelFlags,
    ) -> Result<OutboundResponse, UpstreamError> {
        if response.status.is_success() {
            return Ok(response);
        }
        let status = response.status.as_u16();
        let headers = response.headers.clone();
        let body = response
            .bytes_limited(MAX_ERROR_BYTES)
            .await
            .unwrap_or_default();
        let spec = &self.upstream.spec;
        let hooked = self
            .upstream
            .hook
            .zip(protocol)
            .and_then(|(hook, protocol)| {
                let cx = QuirkCx {
                    spec,
                    protocol,
                    model,
                    flags,
                };
                hook.classify_error(&cx, status, &headers, &body)
            });
        let class = hooked.unwrap_or_else(|| classify(status, &body, spec.error_rules()));
        let configured = &spec.spec().errors.retry_after_headers;
        let names: Vec<&str> = if configured.is_empty() {
            vec![DEFAULT_RETRY_AFTER]
        } else {
            configured.iter().map(String::as_str).collect()
        };
        tracing::debug!(status, class = class.name(), "compat_upstream_error");
        Err(UpstreamError {
            class,
            status: Some(status),
            provider_code: provider_code(&body, class),
            retry_after: retry_after(&headers, &names, self.clock.now()),
            sent: true,
        })
    }

    async fn non_streaming<W: Wire>(
        &self,
        call: Call<'_, W>,
    ) -> Result<(W::Resp, Usage), UpstreamError> {
        let route = PodRoute::of(&call);
        let out = self.outbound(call.request, call.deployment, call.credentials, route)?;
        let model = out.model.clone();
        let flags = out.flags;
        let bytes = self
            .exchange(
                out,
                Some(W::PROTOCOL.protocol()),
                &call.timeouts,
                call.request_budget,
            )
            .await?;
        self.upstream.parse::<W>(&bytes, &model, flags)
    }

    /// A generative call: streamed when the client asked for a stream (a hook may make the
    /// upstream call unstreamed; the complete response is then streamed back).
    async fn generate<W: Streamed>(
        &self,
        call: Call<'_, W>,
    ) -> Result<Outcome<W::Resp, W::Chunk>, UpstreamError> {
        let wanted = call.request.streaming();
        let route = PodRoute::of(&call);
        let beta = self.beta_header(&call);
        let mut out = self.outbound(call.request, call.deployment, call.credentials, route)?;
        if let (Some(beta), Outgoing::Buffered(request)) = (beta, &mut out.request) {
            request
                .headers_mut()
                .insert(HeaderName::from_static(crate::betas::BETA_HEADER), beta);
        }
        let model = out.model.clone();
        let flags = out.flags;
        match (wanted, out.streaming) {
            (false, true) => {
                tracing::error!(spec = %self.upstream.spec.spec().id, "compat_quirk_turned_streaming_on");
                Err(refused(UpstreamErrorClass::Server))
            }
            (false, false) => {
                let bytes = self
                    .exchange(
                        out,
                        Some(W::PROTOCOL.protocol()),
                        &call.timeouts,
                        call.request_budget,
                    )
                    .await?;
                let (resp, usage) = self.upstream.parse::<W>(&bytes, &model, flags)?;
                Ok(Outcome::Complete(resp, usage))
            }
            (true, false) => {
                let bytes = self
                    .exchange(
                        out,
                        Some(W::PROTOCOL.protocol()),
                        &call.timeouts,
                        call.request_budget,
                    )
                    .await?;
                let (resp, usage) = self.upstream.parse::<W>(&bytes, &model, flags)?;
                let chunks = W::as_chunks(resp).ok_or_else(|| {
                    tracing::error!(spec = %self.upstream.spec.spec().id, "compat_unstreamed_response_cannot_stream");
                    sent_failure(UpstreamErrorClass::Server)
                })?;
                let items = chunks
                    .into_iter()
                    .map(|chunk| Ok(StreamItem::Event(chunk)))
                    .chain(std::iter::once(Ok(StreamItem::Usage(usage))));
                Ok(Outcome::Stream(stream::iter(items).boxed()))
            }
            (true, true) => {
                let first_by =
                    attempt_deadline(Instant::now(), call.timeouts.ttft, call.request_budget);
                let timeouts = call.timeouts;
                let opened = async {
                    let sent = out.transport.send(out.request, &timeouts).await?;
                    self.success(sent.response, Some(W::PROTOCOL.protocol()), &model, flags)
                        .await
                };
                let response = complete_by(opened, first_by).await?;
                let cx = QuirkCx {
                    spec: &self.upstream.spec,
                    protocol: W::PROTOCOL.protocol(),
                    model: &model,
                    flags,
                };
                let response = self.upstream.stream_or_json_failure(response, &cx).await?;
                let events = self.upstream.clone().events::<W>(response, model, flags);
                Ok(Outcome::Stream(
                    stream_by(events, first_by, timeouts.idle, |item| {
                        matches!(item, StreamItem::Event(chunk) if W::carries_content(chunk))
                    })
                    .boxed(),
                ))
            }
        }
    }

    async fn count_tokens_call(
        &self,
        call: Call<'_, messages::CountTokensRequest>,
    ) -> Result<messages::CountTokensResponse, UpstreamError> {
        let spec = &self.upstream.spec;
        let d = call.deployment;
        let path = spec
            .spec()
            .endpoint
            .paths
            .count_tokens
            .as_deref()
            .ok_or_else(|| refused(UpstreamErrorClass::BadRequest))?;
        let model = model_of(d).into_owned();
        let protocol = SpecProtocol::Messages;
        if !spec.endpoints_for(&model).contains(protocol.protocol()) {
            return Err(refused(UpstreamErrorClass::BadRequest));
        }
        let base = spec
            .base_url(d.base_url)
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        let flags = spec.flags_of(d.flags);
        let cx = QuirkCx {
            spec,
            protocol: protocol.protocol(),
            model: &model,
            flags,
        };
        let mut url = self.upstream.url(&cx, path, base, &d.row.endpoint);
        let route = PodRoute::of(&call);
        let credentials = call.credentials;
        let timeouts = call.timeouts;
        let budget = call.request_budget;
        let content = serde_json::to_value(&call.request.messages)
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        crate::media::check_media(COUNT_TOKENS_QUIRK, &content)
            .map_err(|_| refused(UpstreamErrorClass::BadRequest))?;
        let body = serde_json::to_vec(&messages::CountTokensRequest {
            model: model.clone(),
            ..call.request
        })
        .map_err(|_| refused(UpstreamErrorClass::Server))?;
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static(JSON));
        headers.insert(ACCEPT, HeaderValue::from_static(JSON));
        self.authorize(&mut headers, &mut url, credentials, Some(protocol))?;
        let request = build(Method::POST, &url, headers, Bytes::from(body))?;
        let transport = Transport::new(self.http.clone(), self.global_policy.clone(), d, route)?;
        let out = Outbound {
            transport,
            request: request.into(),
            model,
            flags,
            streaming: false,
        };
        let bytes = self
            .exchange(out, Some(protocol.protocol()), &timeouts, budget)
            .await?;
        serde_json::from_slice(&bytes).map_err(|_| malformed())
    }

    async fn models(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
    ) -> Result<Vec<ListedModel>, UpstreamError> {
        let spec = &self.upstream.spec;
        let base = spec
            .base_url(d.base_url)
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        let model = model_of(d).into_owned();
        let flags = spec.flags_of(d.flags);
        let cx = QuirkCx {
            spec,
            protocol: litellm_ports::provider::Protocol::Chat,
            model: &model,
            flags,
        };
        let path = spec
            .spec()
            .endpoint
            .paths
            .models
            .as_deref()
            .unwrap_or("/models");
        let mut url = self.upstream.url(&cx, path, base, &d.row.endpoint);
        let mut headers = HeaderMap::new();
        headers.insert(ACCEPT, HeaderValue::from_static(JSON));
        self.authorize(&mut headers, &mut url, credentials, None)?;
        let request = build(Method::GET, &url, headers, Bytes::new())?;
        let route = PodRoute {
            session: None,
            attempt_index: 0,
        };
        let transport = Transport::new(self.http.clone(), self.global_policy.clone(), d, route)?;
        let timeouts = Timeouts::default();
        let started = Instant::now();
        let budget = started
            .checked_add(timeouts.total_non_stream)
            .unwrap_or(started);
        let out = Outbound {
            transport,
            request: request.into(),
            model,
            flags,
            streaming: false,
        };
        let bytes = self
            .exchange(out, Some(Protocol::Chat), &timeouts, budget)
            .await?;
        let list: models::ModelList = serde_json::from_slice(&bytes).map_err(|_| malformed())?;
        Ok(list
            .data
            .into_iter()
            .map(|m| ListedModel {
                id: m.id,
                created: m.created.and_then(|c| i64::try_from(c).ok()),
                owned_by: m.owned_by,
            })
            .collect())
    }
}

pub(crate) struct Outbound {
    pub(crate) transport: Transport,
    pub(crate) request: Outgoing,
    pub(crate) model: String,
    pub(crate) flags: ModelFlags,
    pub(crate) streaming: bool,
}

impl Upstream {
    /// Runs the hook, then refuses a result that names a parameter the matrix does not offer,
    /// changes the output cap, or exposes the bound to an input it did not see (§7.4.4, §7.4.5:
    /// hooks never widen the support table or change the bound).
    fn rewrite<W: Wire>(
        &self,
        cx: &QuirkCx<'_>,
        req: W,
        matrix: &ParamMatrix,
    ) -> Result<(W, HeaderMap), UpstreamError> {
        let Some(hook) = self.hook else {
            return Ok((req, HeaderMap::new()));
        };
        let before: BTreeSet<String> = req.present().into_iter().collect();
        let cap = req.output_cap(&self.spec);
        let body = req.into_body();
        let exposed = Exposure::of(&body, cx.flags.thinking_always_on);
        let mut upstream = UpstreamRequest {
            body,
            headers: HeaderMap::new(),
        };
        let report = hook.rewrite_request(cx, &mut upstream).map_err(|err| {
            tracing::info!(quirk = err.quirk, reason = %err.reason, "compat_quirk_refused_request");
            refused(UpstreamErrorClass::BadRequest)
        })?;
        if !report.rewritten.is_empty() {
            tracing::debug!(quirk = hook.id(), rewritten = ?report.rewritten, lossy = ?report.lossy, "compat_quirk_rewrote_request");
        }
        let cost_bound = &self.spec.spec().cost_bound;
        let after = Exposure::of(&upstream.body, cx.flags.thinking_always_on);
        if let Some(input) = exposed.widened(&after, cost_bound) {
            tracing::error!(
                quirk = hook.id(),
                input,
                "compat_quirk_widened_the_cost_bound"
            );
            return Err(hook_bug(hook, "widened the cost bound"));
        }
        let req =
            W::from_body(upstream.body).ok_or_else(|| hook_bug(hook, "changed the protocol"))?;
        let shape = ParamShape::for_protocol(W::PROTOCOL);
        let widened = req.present().into_iter().find(|name| {
            !before.contains(name) && shape.knows(name) && !matrix.supported.contains(name)
        });
        if let Some(name) = widened {
            tracing::error!(quirk = hook.id(), param = %name, "compat_quirk_added_unsupported_param");
            return Err(hook_bug(hook, "added an unsupported parameter"));
        }
        if req.output_cap(&self.spec) != cap {
            return Err(hook_bug(hook, "changed the output cap"));
        }
        Ok((req, upstream.headers))
    }

    /// The hook's per-model URL, else `base` + `path`, with the spec's fixed query.
    fn url(&self, cx: &QuirkCx<'_>, path: &str, base: &Url, endpoint: &Endpoint) -> Url {
        if let Some(url) = self.hook.and_then(|hook| hook.resolve_url(cx, endpoint)) {
            return url;
        }
        self.join(path, base)
    }

    /// The hook's wire renames as the rename pairs the serializer applies.
    fn wire_renames(&self, cx: &QuirkCx<'_>) -> Vec<(String, String)> {
        self.hook
            .map(|hook| hook.wire_renames(cx))
            .unwrap_or_default()
            .iter()
            .map(|(from, to)| ((*from).to_owned(), (*to).to_owned()))
            .collect()
    }

    /// `base` + `path`, with the spec's fixed query.
    fn join(&self, path: &str, base: &Url) -> Url {
        let mut url = base.clone();
        url.set_path(&format!("{}{path}", base.path().trim_end_matches('/')));
        let query = &self.spec.spec().endpoint.query;
        if !query.is_empty() {
            url.query_pairs_mut().extend_pairs(query.iter());
        }
        url
    }

    /// The error a hook found in a 2xx body: classified by the hook's class, else by its status
    /// and the spec's error rules. The request ran, so the failure is a sent one.
    fn business_error(&self, failure: BusinessFailure) -> UpstreamError {
        let class = failure
            .class
            .unwrap_or_else(|| classify(failure.status, &[], self.spec.error_rules()));
        tracing::warn!(
            spec = %self.spec.spec().id,
            status = failure.status,
            class = class.name(),
            "compat_business_error_in_a_success_answer"
        );
        UpstreamError {
            class,
            status: Some(failure.status),
            provider_code: failure.provider_code.map(|code| bounded_code(code, class)),
            retry_after: None,
            sent: true,
        }
    }

    /// The response of a streamed request, unless the upstream answered it with one JSON body
    /// where its hook says it may: that body is a business error envelope or it is refused,
    /// never read as events.
    async fn stream_or_json_failure(
        &self,
        response: OutboundResponse,
        cx: &QuirkCx<'_>,
    ) -> Result<OutboundResponse, UpstreamError> {
        let Some(hook) = self.hook.filter(|hook| hook.answers_stream_with_json(cx)) else {
            return Ok(response);
        };
        let is_json = response
            .headers
            .get(CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| value.trim_start().to_ascii_lowercase().starts_with(JSON));
        if !is_json {
            return Ok(response);
        }
        let body = response
            .bytes_limited(MAX_ERROR_BYTES)
            .await
            .map_err(|_| malformed())?;
        if let Some(failure) = serde_json::from_slice::<Value>(&body)
            .ok()
            .and_then(|value| hook.business_failure(cx, &value))
        {
            return Err(self.business_error(failure));
        }
        tracing::error!(spec = %self.spec.spec().id, "compat_stream_answered_with_json");
        Err(malformed())
    }

    /// `bytes` as a `T`, after the hook has rewritten the raw JSON when it asks to.
    fn typed<T: DeserializeOwned>(
        &self,
        cx: &QuirkCx<'_>,
        bytes: &[u8],
    ) -> Result<T, UpstreamError> {
        let Some(hook) = self.hook.filter(|hook| hook.rewrites_raw(cx)) else {
            return serde_json::from_slice(bytes).map_err(|_| malformed());
        };
        let mut value: Value = serde_json::from_slice(bytes).map_err(|_| malformed())?;
        if let Some(failure) = hook.business_failure(cx, &value) {
            return Err(self.business_error(failure));
        }
        hook.rewrite_raw(cx, &mut value).map_err(|err| {
            tracing::info!(quirk = err.quirk, reason = %err.reason, "compat_quirk_refused_response");
            malformed()
        })?;
        serde_json::from_value(value).map_err(|_| malformed())
    }

    fn parse<W: Wire>(
        &self,
        bytes: &[u8],
        model: &str,
        flags: ModelFlags,
    ) -> Result<(W::Resp, Usage), UpstreamError> {
        let cx = QuirkCx {
            spec: &self.spec,
            protocol: W::PROTOCOL.protocol(),
            model,
            flags,
        };
        let resp: W::Resp = self.typed(&cx, bytes)?;
        let peek: Peek<'_> = serde_json::from_slice(bytes).map_err(|_| malformed())?;
        let usage = match peek.usage {
            Some(raw) => self.usage(W::PROTOCOL, &object_of(raw)?, peek.tier().as_deref())?,
            None => Usage::estimated(),
        };
        let resp = match self.hook {
            None => resp,
            Some(hook) => {
                let mut wrapped = W::wrap_response(resp);
                hook.rewrite_response(&cx, &mut wrapped)
                    .map_err(|_| malformed())?;
                W::unwrap_response(wrapped)
                    .ok_or_else(|| hook_bug(hook, "changed the response protocol"))?
            }
        };
        Ok((resp, usage))
    }

    /// Normalized usage of a usage object; `usage.source = estimated` never reads it.
    fn usage(
        &self,
        protocol: SpecProtocol,
        usage: &Map<String, Value>,
        tier: Option<&str>,
    ) -> Result<Usage, UpstreamError> {
        if self.spec.spec().usage.source == UsageSourceSpec::Estimated || usage.is_empty() {
            return Ok(Usage::estimated());
        }
        let named: UsageMapping = self
            .spec
            .spec()
            .usage
            .mapping
            .parse()
            .map_err(|_| malformed())?;
        let normalized = match self.normalize(protocol, named, Value::Object(usage.clone()), tier) {
            Ok(normalized) => normalized,
            Err(Unread::Refused) => return Err(malformed()),
            Err(Unread::Unreadable) => return self.unreadable(),
        };
        if protocol == SpecProtocol::Embeddings {
            return Ok(normalized);
        }
        self.with_extras(normalized, usage)
    }

    fn unreadable(&self) -> Result<Usage, UpstreamError> {
        match self.spec.spec().usage.unreadable {
            UnreadableUsageSpec::Malformed => Err(malformed()),
            UnreadableUsageSpec::Estimated => {
                tracing::warn!(spec = %self.spec.spec().id, "compat_usage_unreadable_estimated");
                Ok(Usage::estimated())
            }
        }
    }

    fn normalize(
        &self,
        protocol: SpecProtocol,
        named: UsageMapping,
        value: Value,
        tier: Option<&str>,
    ) -> Result<Usage, Unread> {
        let mapping = match protocol {
            SpecProtocol::Messages => UsageMapping::Anthropic,
            SpecProtocol::Responses if named == UsageMapping::Xai => UsageMapping::Xai,
            SpecProtocol::Responses => UsageMapping::OpenAiResponses,
            SpecProtocol::Embeddings => {
                return embeddings_usage(value, self.spec.spec().usage.embeddings_input);
            }
            SpecProtocol::Chat | SpecProtocol::TextCompletion => named,
        };
        let run = |tier: Option<&str>| -> Result<Result<Usage, UsageError>, Unread> {
            Ok(match mapping {
                UsageMapping::OpenAiChat => {
                    from_value::<OpenAiChatUsage>(value.clone())?.normalize(tier)
                }
                UsageMapping::DeepSeek => from_value::<DeepSeekUsage>(value.clone())?.normalize(),
                UsageMapping::Xai if protocol == SpecProtocol::Responses => {
                    from_value::<XaiResponsesUsage>(value.clone())?.normalize()
                }
                UsageMapping::Xai => from_value::<XaiChatUsage>(value.clone())?.normalize(),
                UsageMapping::OpenAiResponses => {
                    from_value::<OpenAiResponsesUsage>(value.clone())?.normalize(tier)
                }
                UsageMapping::Anthropic => from_value::<AnthropicUsage>(value.clone())?.normalize(),
                UsageMapping::Gemini | UsageMapping::BedrockConverse | UsageMapping::CohereV2 => {
                    tracing::error!(spec = %self.spec.spec().id, "compat_usage_mapping_not_openai_shaped");
                    return Err(Unread::Refused);
                }
            })
        };
        let normalized = match run(tier)? {
            Err(UsageError::UnknownServiceTier(raw)) => {
                tracing::error!(
                    spec = %self.spec.spec().id,
                    tier = %raw.chars().take(32).collect::<String>().escape_debug(),
                    "compat_unknown_service_tier"
                );
                run(None)?.map(|usage| Usage {
                    service_tier: ServiceTier::Priority,
                    usage_source: UsageSource::Estimated,
                    ..usage
                })
            }
            other => other,
        };
        normalized.map_err(|err| {
            tracing::warn!(error = %err, "compat_usage_not_normalized");
            Unread::Unreadable
        })
    }

    /// The hook's provider-specific meters, which replace the figures of the same name. A name the
    /// spec does not list, or that is not a meter, fails closed.
    fn with_extras(
        &self,
        mut usage: Usage,
        raw: &Map<String, Value>,
    ) -> Result<Usage, UpstreamError> {
        let listed = &self.spec.spec().usage.extras;
        let Some(hook) = self.hook.filter(|_| !listed.is_empty()) else {
            return Ok(usage);
        };
        let raw = serde_json::value::to_raw_value(raw).map_err(|_| malformed())?;
        let extras = hook.usage_extras(&raw).map_err(|err| {
            tracing::warn!(quirk = err.quirk, reason = %err.reason, "compat_usage_extras_refused");
            malformed()
        })?;
        for (name, count) in extras.counts {
            let meter = match name.as_str() {
                "input_uncached" => &mut usage.input_uncached,
                "cache_read" => &mut usage.cache_read,
                "output_reasoning" => &mut usage.output_reasoning,
                _ => {
                    tracing::error!(quirk = hook.id(), meter = %name, "compat_usage_extra_is_not_a_meter");
                    return Err(malformed());
                }
            };
            if !listed.contains(&name) {
                tracing::error!(quirk = hook.id(), meter = %name, "compat_usage_extra_not_in_spec");
                return Err(malformed());
            }
            *meter = count;
        }
        Ok(usage)
    }

    /// Streamed events of `response`, ending with the stream's usage.
    fn events<W: Streamed>(
        self,
        response: OutboundResponse,
        model: String,
        flags: ModelFlags,
    ) -> impl Stream<Item = Result<StreamItem<W::Chunk>, UpstreamError>> + Send + 'static {
        let format = self.spec.spec().streaming.format;
        let frames: BoxStream<'static, Result<Frame, UpstreamError>> = match format {
            StreamFormat::SseOpenai => sse_frames(response.into_stream()).boxed(),
            StreamFormat::Ndjson => ndjson_frames(response.into_stream()).boxed(),
        };
        let done = self
            .spec
            .spec()
            .streaming
            .done_marker
            .clone()
            .unwrap_or_else(|| DEFAULT_DONE_MARKER.to_owned());
        let state = StreamState {
            frames,
            upstream: self,
            model,
            flags,
            done,
            usage: Map::new(),
            tier: None,
            finished: false,
            terminated: false,
        };
        stream::unfold(Some(state), |state| async move {
            let mut state = state?;
            loop {
                if state.finished {
                    let usage = state.upstream.stream_usage(
                        W::PROTOCOL,
                        &state.usage,
                        state.tier.as_deref(),
                    );
                    return Some((usage.map(StreamItem::Usage), None));
                }
                match state.frames.next().await {
                    None if state.terminated => state.finished = true,
                    None => return Some((Err(truncated()), None)),
                    Some(Err(err)) => return Some((Err(err), None)),
                    Some(Ok(frame)) => match state.event::<W>(frame) {
                        Ok(Some(chunk)) => {
                            return Some((Ok(StreamItem::Event(chunk)), Some(state)));
                        }
                        Ok(None) => {}
                        Err(err) => return Some((Err(err), None)),
                    },
                }
            }
        })
    }

    fn stream_usage(
        &self,
        protocol: SpecProtocol,
        usage: &Map<String, Value>,
        tier: Option<&str>,
    ) -> Result<Usage, UpstreamError> {
        let reported = self
            .spec
            .spec()
            .protocols
            .stream_usage(protocol)
            .is_none_or(|mode| mode != StreamUsage::None);
        if reported {
            self.usage(protocol, usage, tier)
        } else {
            Ok(Usage::estimated())
        }
    }
}

struct StreamState {
    frames: BoxStream<'static, Result<Frame, UpstreamError>>,
    upstream: Upstream,
    model: String,
    flags: ModelFlags,
    done: String,
    /// Usage fields seen so far; later non-null values replace earlier ones.
    usage: Map<String, Value>,
    /// The first non-null `service_tier` of the stream.
    tier: Option<String>,
    finished: bool,
    /// Whether the upstream ended the stream itself: a terminal chunk or the done marker.
    terminated: bool,
}

impl StreamState {
    /// The chunk of one frame, `None` for a frame that carries none (comments, the done marker,
    /// a chunk a hook drops).
    fn event<W: Streamed>(&mut self, frame: Frame) -> Result<Option<W::Chunk>, UpstreamError> {
        let data = match frame {
            Frame::Sse(event) => event.data,
            Frame::Line(line) => line,
            Frame::Event(_) => return Err(malformed()),
        };
        if data.trim().is_empty() {
            return Ok(None);
        }
        if data.trim() == self.done {
            self.finished = true;
            self.terminated = true;
            return Ok(None);
        }
        let peek: Peek<'_> = serde_json::from_str(&data).map_err(|_| malformed())?;
        if peek.error.is_some_and(|raw| raw.get() != "null") {
            let class = classify(500, data.as_bytes(), self.upstream.spec.error_rules());
            return Err(sent_failure(class));
        }
        for usage in peek.usages()? {
            merge(&mut self.usage, usage);
        }
        if self.tier.is_none() {
            self.tier = peek.tier();
        }
        let cx = QuirkCx {
            spec: &self.upstream.spec,
            protocol: W::PROTOCOL.protocol(),
            model: &self.model,
            flags: self.flags,
        };
        let chunk: W::Chunk = self.upstream.typed(&cx, data.as_bytes())?;
        self.terminated |= W::is_terminal(&chunk);
        let Some(hook) = self.upstream.hook else {
            return Ok(Some(chunk));
        };
        let mut wrapped = W::wrap_chunk(chunk);
        match hook
            .rewrite_chunk(&cx, &mut wrapped)
            .map_err(|_| malformed())?
        {
            ChunkAction::Drop => Ok(None),
            ChunkAction::Keep => W::unwrap_chunk(wrapped)
                .map(Some)
                .ok_or_else(|| hook_bug(hook, "changed the chunk protocol")),
        }
    }
}

fn merge(into: &mut Map<String, Value>, from: Map<String, Value>) {
    into.extend(from.into_iter().filter(|(_, value)| !value.is_null()));
}

/// The usage-bearing fields of a response body or stream event, read without building the rest.
#[derive(Deserialize)]
struct Peek<'a> {
    #[serde(borrow, default)]
    service_tier: Option<&'a RawValue>,
    #[serde(borrow, default)]
    usage: Option<&'a RawValue>,
    #[serde(borrow, default)]
    response: Option<&'a RawValue>,
    #[serde(borrow, default)]
    message: Option<&'a RawValue>,
    #[serde(borrow, default)]
    error: Option<&'a RawValue>,
}

#[derive(Deserialize)]
struct Nested<'a> {
    #[serde(borrow, default)]
    usage: Option<&'a RawValue>,
    #[serde(borrow, default)]
    service_tier: Option<&'a RawValue>,
}

impl Peek<'_> {
    /// The `service_tier` of the response: its own, else the one of the `response` object a
    /// Responses event nests it in. Absent, null and non-string values read as none.
    fn tier(&self) -> Option<String> {
        self.service_tier.and_then(tier_text).or_else(|| {
            let nested = self
                .response
                .and_then(|raw| serde_json::from_str::<Nested<'_>>(raw.get()).ok())?;
            nested.service_tier.and_then(tier_text)
        })
    }

    /// `message.usage` (Anthropic `message_start`), `response.usage` (Responses events), then the
    /// event's own `usage`, in the order they are merged.
    fn usages(&self) -> Result<Vec<Map<String, Value>>, UpstreamError> {
        let nested = [self.message, self.response]
            .into_iter()
            .flatten()
            .filter(|raw| raw.get().trim_start().starts_with('{'))
            .map(|raw| serde_json::from_str::<Nested<'_>>(raw.get()).map_err(|_| malformed()))
            .collect::<Result<Vec<_>, _>>()?;
        nested
            .iter()
            .filter_map(|n| n.usage)
            .chain(self.usage)
            .map(object_of)
            .collect()
    }
}

fn tier_text(raw: &RawValue) -> Option<String> {
    serde_json::from_str::<Option<String>>(raw.get())
        .ok()
        .flatten()
}

/// A usage value as an object; `null` is empty.
fn object_of(raw: &RawValue) -> Result<Map<String, Value>, UpstreamError> {
    match serde_json::from_str::<Value>(raw.get()).map_err(|_| malformed())? {
        Value::Object(map) => Ok(map),
        Value::Null => Ok(Map::new()),
        _ => Err(malformed()),
    }
}

enum Unread {
    Unreadable,
    Refused,
}

fn from_value<T: DeserializeOwned>(value: Value) -> Result<T, Unread> {
    serde_json::from_value(value).map_err(|_| Unread::Unreadable)
}

/// Embeddings bill input only, counted in the field the spec names.
fn embeddings_usage(value: Value, input: EmbeddingsInputSpec) -> Result<Usage, Unread> {
    let usage: embeddings::Usage = from_value(value)?;
    let input = match input {
        EmbeddingsInputSpec::PromptTokens => usage.prompt_tokens,
        EmbeddingsInputSpec::TotalTokens => usage.total_tokens,
    }
    .ok_or(Unread::Unreadable)?;
    Ok(Usage {
        input_uncached: input,
        requests: 1,
        ..Usage::default()
    })
}

const MAX_PROVIDER_CODE_LEN: usize = 64;

/// The upstream's own code is kept only as a short token of `[a-z0-9_.-]`. Any other value (a
/// host, a URL, a sentence, control characters) is replaced by the class name, so nothing the
/// upstream wrote freely reaches the gateway's callers.
fn bounded_code(code: String, class: UpstreamErrorClass) -> String {
    let token = !code.is_empty()
        && code.len() <= MAX_PROVIDER_CODE_LEN
        && code.bytes().all(|b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b'.' | b'-')
        });
    if token { code } else { class.name().to_owned() }
}

/// `error.code` of an OpenAI- or Anthropic-shaped error body, bounded by `bounded_code`.
fn provider_code(body: &[u8], class: UpstreamErrorClass) -> Option<String> {
    #[derive(Deserialize)]
    struct Body {
        error: Option<Inner>,
    }
    #[derive(Deserialize)]
    struct Inner {
        code: Option<Value>,
        #[serde(rename = "type")]
        kind: Option<String>,
    }
    let inner = serde_json::from_slice::<Body>(body).ok()?.error?;
    let code = match inner.code {
        Some(Value::String(code)) => Some(code),
        Some(Value::Number(code)) => Some(code.to_string()),
        _ => inner.kind,
    };
    code.map(|code| bounded_code(code, class))
}

fn build<B>(
    method: Method,
    url: &Url,
    headers: HeaderMap,
    body: B,
) -> Result<http::Request<B>, UpstreamError> {
    let mut request = http::Request::builder()
        .method(method)
        .uri(url.as_str())
        .body(body)
        .map_err(|_| refused(UpstreamErrorClass::Server))?;
    *request.headers_mut() = headers;
    Ok(request)
}

/// A failure before anything was sent.
fn refused(class: UpstreamErrorClass) -> UpstreamError {
    UpstreamError {
        class,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    }
}

fn sent_failure(class: UpstreamErrorClass) -> UpstreamError {
    UpstreamError {
        sent: true,
        ..refused(class)
    }
}

/// The upstream closed the connection cleanly in the middle of a stream.
fn truncated() -> UpstreamError {
    sent_failure(UpstreamErrorClass::Connection)
}

/// The upstream answered with bytes that are not the protocol's shape.
fn malformed() -> UpstreamError {
    sent_failure(UpstreamErrorClass::Server)
}

fn after_send(err: &litellm_infra_http::HttpError) -> UpstreamError {
    UpstreamError {
        sent: true,
        ..transport_error(err)
    }
}

fn hook_bug(hook: &dyn CompatQuirks, what: &str) -> UpstreamError {
    tracing::error!(quirk = hook.id(), what, "compat_quirk_broke_an_invariant");
    refused(UpstreamErrorClass::Server)
}

/// A protocol request the adapter sends.
trait Wire: ParamTarget + Send + 'static {
    type Resp: DeserializeOwned + Send + 'static;

    fn into_body(self) -> FrozenBody;
    fn from_body(body: FrozenBody) -> Option<Self>
    where
        Self: Sized;
    fn model_mut(&mut self) -> &mut String;
    fn streaming(&self) -> bool;
    /// Fields the gateway sets on every upstream call of the protocol (§8.4, §8.15).
    fn gateway_fields(&mut self, _protocols: &ProtocolsSpec) {}
    /// Shapes message content by the spec's `content` mode (chat only).
    fn apply_content(&mut self, _mode: Option<ContentMode>) -> Result<(), ContentRefused> {
        Ok(())
    }
    fn wrap_response(resp: Self::Resp) -> UpstreamResponse;
    fn unwrap_response(resp: UpstreamResponse) -> Option<Self::Resp>;

    /// The client-supplied content that can name media: checked before anything is sent.
    fn client_media(&self) -> Result<Value, serde_json::Error> {
        Ok(Value::Null)
    }

    /// The output cap the request sends (the first cap alias it sets).
    fn output_cap(&self, spec: &ValidatedSpec) -> Option<u64> {
        spec.cap_aliases(Self::PROTOCOL)
            .into_iter()
            .find_map(|name| self.cap(name))
    }
}

/// A protocol with a streamed response.
trait Streamed: Wire {
    type Chunk: DeserializeOwned + Send + 'static;

    fn wrap_chunk(chunk: Self::Chunk) -> UpstreamChunk;
    fn unwrap_chunk(chunk: UpstreamChunk) -> Option<Self::Chunk>;
    /// Whether the chunk carries generated output, which is what the ttft limit waits for.
    fn carries_content(chunk: &Self::Chunk) -> bool;
    /// Whether the chunk is the protocol's own end of the stream (a finish reason, `message_stop`,
    /// a terminal response event); a stream that closes without one and without the done marker
    /// was cut.
    fn is_terminal(chunk: &Self::Chunk) -> bool;
    /// A complete response as stream chunks, for a call a hook sent unstreamed.
    fn as_chunks(_resp: Self::Resp) -> Option<Vec<Self::Chunk>> {
        None
    }
}

fn include_usage(options: &mut Option<chat::StreamOptions>) {
    options
        .get_or_insert_with(|| chat::StreamOptions {
            include_usage: None,
            extra: Extra::new(),
        })
        .include_usage = Some(true);
}

impl Wire for chat::Request {
    type Resp = chat::Response;

    fn client_media(&self) -> Result<Value, serde_json::Error> {
        serde_json::to_value(&self.messages)
    }

    fn into_body(self) -> FrozenBody {
        FrozenBody::Chat(self)
    }
    fn from_body(body: FrozenBody) -> Option<Self> {
        match body {
            FrozenBody::Chat(req) => Some(req),
            _ => None,
        }
    }
    fn model_mut(&mut self) -> &mut String {
        &mut self.model
    }
    fn streaming(&self) -> bool {
        self.stream == Some(true)
    }
    fn apply_content(&mut self, mode: Option<ContentMode>) -> Result<(), ContentRefused> {
        params::apply_content(self, mode)
    }
    fn gateway_fields(&mut self, protocols: &ProtocolsSpec) {
        if self.streaming()
            && protocols.stream_usage(SpecProtocol::Chat) == Some(StreamUsage::StreamOptions)
        {
            include_usage(&mut self.stream_options);
        }
    }
    fn wrap_response(resp: chat::Response) -> UpstreamResponse {
        UpstreamResponse::Chat(resp)
    }
    fn unwrap_response(resp: UpstreamResponse) -> Option<chat::Response> {
        match resp {
            UpstreamResponse::Chat(resp) => Some(resp),
            _ => None,
        }
    }
}

impl Streamed for chat::Request {
    type Chunk = chat::Chunk;

    fn carries_content(chunk: &chat::Chunk) -> bool {
        chunk.carries_content()
    }

    fn is_terminal(chunk: &chat::Chunk) -> bool {
        chunk
            .choices
            .iter()
            .any(|choice| choice.finish_reason.value().is_some())
    }

    fn wrap_chunk(chunk: chat::Chunk) -> UpstreamChunk {
        UpstreamChunk::Chat(chunk)
    }
    fn unwrap_chunk(chunk: UpstreamChunk) -> Option<chat::Chunk> {
        match chunk {
            UpstreamChunk::Chat(chunk) => Some(chunk),
            _ => None,
        }
    }
    fn as_chunks(resp: chat::Response) -> Option<Vec<chat::Chunk>> {
        Some(vec![chat_chunk(resp)])
    }
}

/// A complete chat response as one chunk carrying every choice's whole message.
fn chat_chunk(resp: chat::Response) -> chat::Chunk {
    let choices = resp
        .choices
        .into_iter()
        .map(|choice| {
            let message = choice.message;
            let tool_calls = message.tool_calls.map(|calls| {
                calls
                    .into_iter()
                    .zip(0u32..)
                    .map(|(call, index)| chat::ToolCallDelta {
                        index,
                        id: Some(call.id),
                        kind: Some(call.kind),
                        function: Some(chat::FunctionCallDelta {
                            name: Some(call.function.name),
                            arguments: Some(call.function.arguments),
                            extra: call.function.extra,
                        }),
                        extra: call.extra,
                    })
                    .collect()
            });
            chat::ChunkChoice {
                index: choice.index,
                delta: chat::Delta {
                    role: Nullable::Value(message.role),
                    content: message.content,
                    refusal: message.refusal,
                    tool_calls,
                    reasoning_content: message.reasoning_content,
                    thinking_blocks: message.thinking_blocks,
                    extra: message.extra,
                },
                finish_reason: choice.finish_reason,
                logprobs: choice.logprobs,
                extra: choice.extra,
            }
        })
        .collect();
    chat::Chunk {
        id: Some(resp.id),
        object: Some("chat.completion.chunk".to_owned()),
        created: Some(resp.created),
        model: Some(resp.model),
        choices,
        usage: resp.usage,
        system_fingerprint: resp.system_fingerprint,
        service_tier: resp.service_tier,
        extra: resp.extra,
    }
}

impl Wire for completions::Request {
    type Resp = completions::Response;

    fn into_body(self) -> FrozenBody {
        FrozenBody::Completions(self)
    }
    fn from_body(body: FrozenBody) -> Option<Self> {
        match body {
            FrozenBody::Completions(req) => Some(req),
            _ => None,
        }
    }
    fn model_mut(&mut self) -> &mut String {
        &mut self.model
    }
    fn streaming(&self) -> bool {
        self.stream == Some(true)
    }
    fn gateway_fields(&mut self, protocols: &ProtocolsSpec) {
        if self.streaming()
            && protocols.stream_usage(SpecProtocol::TextCompletion)
                == Some(StreamUsage::StreamOptions)
        {
            include_usage(&mut self.stream_options);
        }
    }
    fn wrap_response(resp: completions::Response) -> UpstreamResponse {
        UpstreamResponse::Completions(resp)
    }
    fn unwrap_response(resp: UpstreamResponse) -> Option<completions::Response> {
        match resp {
            UpstreamResponse::Completions(resp) => Some(resp),
            _ => None,
        }
    }
}

impl Streamed for completions::Request {
    type Chunk = completions::Chunk;

    fn carries_content(chunk: &completions::Chunk) -> bool {
        chunk.chunk_carries_content()
    }

    fn is_terminal(chunk: &completions::Chunk) -> bool {
        chunk
            .choices
            .iter()
            .any(|choice| choice.finish_reason.value().is_some())
    }

    fn wrap_chunk(chunk: completions::Chunk) -> UpstreamChunk {
        UpstreamChunk::Completions(chunk)
    }
    fn unwrap_chunk(chunk: UpstreamChunk) -> Option<completions::Chunk> {
        match chunk {
            UpstreamChunk::Completions(chunk) => Some(chunk),
            _ => None,
        }
    }
}

impl Wire for responses::Request {
    type Resp = responses::Response;

    fn client_media(&self) -> Result<Value, serde_json::Error> {
        serde_json::to_value(&self.input)
    }

    fn into_body(self) -> FrozenBody {
        FrozenBody::Responses(self)
    }
    fn from_body(body: FrozenBody) -> Option<Self> {
        match body {
            FrozenBody::Responses(req) => Some(req),
            _ => None,
        }
    }
    fn model_mut(&mut self) -> &mut String {
        &mut self.model
    }
    fn streaming(&self) -> bool {
        self.stream == Some(true)
    }
    /// The gateway never lets the upstream store a response (§8.15, `store = force_false`),
    /// except in a conversation the provider itself stores (§8.18.4.6).
    fn gateway_fields(&mut self, _protocols: &ProtocolsSpec) {
        if self.conversation.is_none() {
            self.store = Some(false);
        }
    }
    fn wrap_response(resp: responses::Response) -> UpstreamResponse {
        UpstreamResponse::Responses(resp)
    }
    fn unwrap_response(resp: UpstreamResponse) -> Option<responses::Response> {
        match resp {
            UpstreamResponse::Responses(resp) => Some(resp),
            _ => None,
        }
    }
}

impl Streamed for responses::Request {
    type Chunk = responses::StreamEvent;

    fn carries_content(chunk: &responses::StreamEvent) -> bool {
        chunk.carries_content()
    }

    fn is_terminal(chunk: &responses::StreamEvent) -> bool {
        chunk.is_terminal()
    }

    fn wrap_chunk(chunk: responses::StreamEvent) -> UpstreamChunk {
        UpstreamChunk::Responses(chunk)
    }
    fn unwrap_chunk(chunk: UpstreamChunk) -> Option<responses::StreamEvent> {
        match chunk {
            UpstreamChunk::Responses(chunk) => Some(chunk),
            _ => None,
        }
    }
}

impl Wire for messages::Request {
    type Resp = messages::Response;

    fn client_media(&self) -> Result<Value, serde_json::Error> {
        serde_json::to_value(&self.messages)
    }

    fn into_body(self) -> FrozenBody {
        FrozenBody::Messages(self)
    }
    fn from_body(body: FrozenBody) -> Option<Self> {
        match body {
            FrozenBody::Messages(req) => Some(req),
            _ => None,
        }
    }
    fn model_mut(&mut self) -> &mut String {
        &mut self.model
    }
    fn streaming(&self) -> bool {
        self.stream == Some(true)
    }
    fn wrap_response(resp: messages::Response) -> UpstreamResponse {
        UpstreamResponse::Messages(resp)
    }
    fn unwrap_response(resp: UpstreamResponse) -> Option<messages::Response> {
        match resp {
            UpstreamResponse::Messages(resp) => Some(resp),
            _ => None,
        }
    }
    /// `max_tokens` is a required field of the request, never an optional parameter.
    fn output_cap(&self, _spec: &ValidatedSpec) -> Option<u64> {
        Some(self.max_tokens)
    }
}

impl Streamed for messages::Request {
    type Chunk = messages::StreamEvent;

    fn carries_content(chunk: &messages::StreamEvent) -> bool {
        chunk.carries_content()
    }

    fn is_terminal(chunk: &messages::StreamEvent) -> bool {
        matches!(chunk, messages::StreamEvent::MessageStop(_))
    }

    fn wrap_chunk(chunk: messages::StreamEvent) -> UpstreamChunk {
        UpstreamChunk::Messages(chunk)
    }
    fn unwrap_chunk(chunk: UpstreamChunk) -> Option<messages::StreamEvent> {
        match chunk {
            UpstreamChunk::Messages(chunk) => Some(chunk),
            _ => None,
        }
    }
}

impl Wire for embeddings::Request {
    type Resp = embeddings::Response;

    fn into_body(self) -> FrozenBody {
        FrozenBody::Embeddings(self)
    }
    fn from_body(body: FrozenBody) -> Option<Self> {
        match body {
            FrozenBody::Embeddings(req) => Some(req),
            _ => None,
        }
    }
    fn model_mut(&mut self) -> &mut String {
        &mut self.model
    }
    fn streaming(&self) -> bool {
        false
    }
    fn wrap_response(resp: embeddings::Response) -> UpstreamResponse {
        UpstreamResponse::Embeddings(resp)
    }
    fn unwrap_response(resp: UpstreamResponse) -> Option<embeddings::Response> {
        match resp {
            UpstreamResponse::Embeddings(resp) => Some(resp),
            _ => None,
        }
    }
}

impl Provider for CompatAdapter {
    fn credentials_for(
        &self,
        key: &litellm_util::secret::SecretValue,
    ) -> Option<litellm_ports::provider::ResolvedCredentials> {
        self.credentials_for(None, key)
    }

    fn id(&self) -> ProviderId {
        ProviderId(self.upstream.spec.spec().id.clone())
    }

    fn caller_credential(&self) -> litellm_ports::provider::CallerCredential {
        if self.upstream.spec.spec().auth.personal_connection {
            litellm_ports::provider::CallerCredential::PersonalConnection
        } else {
            litellm_ports::provider::CallerCredential::Deployment
        }
    }

    fn capabilities(&self, d: &DeploymentView<'_>) -> Capabilities {
        self.upstream.spec.capabilities(d)
    }

    /// A generative protocol takes what its spec table lists; a declared service takes what its
    /// native implementation reads, or no key at all on the OpenAI wire (user ruling 122).
    fn accepted_extra(
        &self,
        protocol: Protocol,
        d: &DeploymentView<'_>,
    ) -> std::collections::BTreeSet<String> {
        match SpecService::of(protocol) {
            Some(service) => self.service_accepted_extra(service),
            None => self.upstream.spec.accepted_extra(protocol, d),
        }
    }

    fn proven_zero_statuses(&self, _d: &DeploymentView<'_>) -> std::collections::BTreeSet<u16> {
        let settlement = &self.upstream.spec.spec().settlement;
        settlement
            .proven_zero
            .union(&settlement.proven_zero_5xx)
            .copied()
            .collect()
    }
}

impl ChatProvider for CompatAdapter {
    fn chat<'a>(
        &'a self,
        call: Call<'a, chat::Request>,
    ) -> CallResult<'a, chat::Response, chat::Chunk> {
        Box::pin(self.generate(call))
    }
}

impl CompletionProvider for CompatAdapter {
    fn complete<'a>(
        &'a self,
        call: Call<'a, completions::Request>,
    ) -> CallResult<'a, completions::Response, completions::Chunk> {
        Box::pin(self.generate(call))
    }
}

impl ResponsesProvider for CompatAdapter {
    fn responses<'a>(
        &'a self,
        call: Call<'a, responses::Request>,
    ) -> CallResult<'a, responses::Response, responses::StreamEvent> {
        Box::pin(self.generate(call))
    }
}

impl MessagesProvider for CompatAdapter {
    fn messages<'a>(
        &'a self,
        call: Call<'a, messages::Request>,
    ) -> CallResult<'a, messages::Response, messages::StreamEvent> {
        Box::pin(self.generate(call))
    }
}

impl EmbeddingsProvider for CompatAdapter {
    fn embed<'a>(
        &'a self,
        call: Call<'a, embeddings::Request>,
    ) -> BoxFuture<'a, Result<(embeddings::Response, Usage), UpstreamError>> {
        Box::pin(self.non_streaming(call))
    }
}

impl ModelListingProvider for CompatAdapter {
    fn refreshes_model_info(&self) -> bool {
        self.upstream.spec.spec().model_listing.remote_model_info
    }

    fn list_models<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
    ) -> BoxFuture<'a, Result<Vec<ListedModel>, UpstreamError>> {
        Box::pin(self.models(d, c))
    }
}

impl CostBoundProvider for CompatAdapter {
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &litellm_domain::cost::version::PriceVersion,
    ) -> Result<litellm_domain::cost::bound::UpperBound, litellm_domain::cost::bound::Unboundable>
    {
        self.bound.bound(d, req, price)
    }
}

impl CountTokensProvider for CompatAdapter {
    fn count_tokens<'a>(
        &'a self,
        call: Call<'a, messages::CountTokensRequest>,
    ) -> BoxFuture<'a, Result<messages::CountTokensResponse, UpstreamError>> {
        Box::pin(self.count_tokens_call(call))
    }
}

/// Why a built-in spec cannot become an adapter.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BuildError {
    #[error("the built-in spec does not parse: {0}")]
    Parse(crate::spec::SpecError),
    #[error("the built-in spec is invalid: {0:?}")]
    Invalid(Vec<crate::spec::SpecError>),
    #[error(transparent)]
    Quirk(#[from] UnregisteredQuirk),
}

/// The adapter of a built-in provider spec: parsed, validated against `tokenizers` and
/// `quirks`, and bound to `deps` with that quirk registry.
pub fn build_builtin(
    text: &str,
    tokenizers: &[&'static str],
    deps: &CompatDeps,
    quirks: &'static QuirkRegistry,
) -> Result<CompatAdapter, BuildError> {
    let parsed = crate::spec::ProviderSpec::from_toml(text).map_err(BuildError::Parse)?;
    let spec = crate::validate::validate(
        parsed,
        &crate::spec::KnownIds::default(),
        tokenizers,
        quirks,
    )
    .map_err(BuildError::Invalid)?;
    let deps = CompatDeps {
        quirks,
        ..deps.clone()
    };
    Ok(CompatAdapter::new(deps, Arc::new(spec))?)
}

/// Where a resource request goes: below the service's declared path, or to its declared content
/// path with the upstream's own id as one segment.
#[derive(Clone, Copy)]
pub(crate) enum ResourcePath<'a> {
    Under(&'a [&'a str]),
    Content {
        id: &'a str,
    },
    /// A URL the upstream named: sent to only when it is in the deployment's own origin.
    Vendor(&'a Url),
}

/// `vendor` itself when it is in the origin of `base` and carries no userinfo: the key is sent to
/// no other host.
fn own_origin(vendor: &Url, base: &Url) -> Result<Url, UpstreamError> {
    let own = vendor.origin().is_tuple()
        && vendor.origin() == base.origin()
        && vendor.username().is_empty()
        && vendor.password().is_none();
    if !own {
        tracing::warn!("compat_vendor_url_outside_the_deployment_origin");
        return Err(refused(UpstreamErrorClass::Server));
    }
    Ok(vendor.clone())
}

const CONTENT_SEGMENT: &str = "content";
const ID_PLACEHOLDER: &str = "{id}";

pub(crate) fn is_plain_segment(segment: &str) -> bool {
    !matches!(segment, "" | "." | "..")
}

impl ResourcePath<'_> {
    /// Whether the segments continue the service's path, and the segments themselves. An id that
    /// could change the path is refused before anything is sent.
    fn resolve(&self, content_path: Option<&str>) -> Result<(bool, Vec<String>), UpstreamError> {
        match self {
            ResourcePath::Under(segments) => {
                if !segments.iter().all(|segment| is_plain_segment(segment)) {
                    return Err(refused(UpstreamErrorClass::BadRequest));
                }
                Ok((true, segments.iter().map(|s| (*s).to_owned()).collect()))
            }
            ResourcePath::Content { id } => {
                if !is_plain_segment(id) {
                    return Err(refused(UpstreamErrorClass::BadRequest));
                }
                match content_path {
                    Some(template) => Ok((
                        false,
                        template
                            .trim_start_matches('/')
                            .split('/')
                            .map(|s| if s == ID_PLACEHOLDER { *id } else { s }.to_owned())
                            .collect(),
                    )),
                    None => Ok((true, vec![(*id).to_owned(), CONTENT_SEGMENT.to_owned()])),
                }
            }
            ResourcePath::Vendor(_) => Err(refused(UpstreamErrorClass::Server)),
        }
    }
}

pub(crate) struct ResourceRequest<'a> {
    pub(crate) method: Method,
    pub(crate) path: ResourcePath<'a>,
    pub(crate) query: &'a [(&'a str, &'a str)],
    pub(crate) accept: &'static str,
    pub(crate) streaming: bool,
}

fn server_root(service: SpecService, base: &Url) -> Url {
    let mut root = base.clone();
    if service == SpecService::Decisions {
        let path = base.path().trim_end_matches('/');
        root.set_path(path.strip_suffix("/v1").unwrap_or(path));
    }
    root
}
