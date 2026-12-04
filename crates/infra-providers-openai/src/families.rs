//! `OpenAiFamilies`: the OpenAI wire for the endpoint families beyond chat, on OpenAI itself and on
//! Azure OpenAI's v1 surface (`{resource}/openai/v1/...`, optional `api-version`). Every request
//! goes through `Transport` (§8.14). A call without credentials is refused, never sent with the
//! host's identity.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Instant;

use crate::azure::{self, Target};
use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::stream::BoxStream;
use http::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE};
use http::{HeaderMap, HeaderName, HeaderValue, Method};
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::usage::UsageSource;
use litellm_infra_http::{HttpClients, OutboundResponse, UrlPolicy};
use litellm_infra_providers_core::deadline::stream_by;
use litellm_infra_providers_core::events::{Parsed, sse_items, sse_named_items};
use litellm_infra_providers_core::exchange::{
    after_send, body_of, build_request, open_stream, parse_json, refused,
};
use litellm_infra_providers_core::form::{FilePart, Form};
use litellm_infra_providers_core::transport::{PodRoute, Transport};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::decisions::DecisionsProvider;
use litellm_ports::provider::{
    AssistantsProvider, AudioProvider, BatchesProvider, Call, CancelAck, Capabilities,
    ContainersProvider, Created, DeleteOutcome, DeploymentView, EvalsProvider, FamilyPorts,
    FilesProvider, FineTuningProvider, ImagesProvider, JobPoll, ModerationsProvider, ParamMatrix,
    PriceLookup, Protocol, ProtocolSet, Provider, ProviderId, ProviderJobRef, ProviderPorts,
    ProviderResourceRef, ResolvedCredentials, StreamItem, UpstreamError, VectorStoresProvider,
    VideoProvider,
};
use litellm_ports::session::{RealtimeProvider, SocketDialer};
use litellm_util::secret::SecretValue;
use serde::Serialize;
use serde::de::DeserializeOwned;
use url::Url;

const AZURE_PREFIX: [&str; 2] = ["openai", "v1"];
const PG_VECTOR_PREFIX: [&str; 1] = ["v1"];
const API_VERSION_PARAM: &str = "api_version";
const API_VERSION_QUERY: &str = "api-version";
const JSON: &str = "application/json";
const EVENT_STREAM: &str = "text/event-stream";
const BETA_HEADER: &str = "openai-beta";
const ASSISTANTS_BETA: &str = "assistants=v2";

/// Statuses OpenAI rejects before any work is done, so a request answered with one is not billed.
const PROVEN_ZERO: [u16; 7] = [400, 401, 403, 404, 409, 422, 429];

/// Which wire an adapter speaks. `PgVector` is the OpenAI vector store wire of the pgvector sidecar
/// (`https://github.com/BerriAI/litellm-pgvector`): the deployment names the sidecar root, the
/// routes sit below `/v1`, and the sidecar takes a Bearer key. It serves no family but vector stores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flavor {
    OpenAi,
    Azure,
    PgVector,
}

impl Flavor {
    pub fn id(self) -> &'static str {
        match self {
            Flavor::OpenAi => crate::OPENAI_ID,
            Flavor::Azure => crate::AZURE_ID,
            Flavor::PgVector => crate::PG_VECTOR_ID,
        }
    }
}

/// What every adapter of one gateway shares.
#[derive(Clone)]
pub struct OpenAiDeps {
    pub http: HttpClients,
    /// The URL policy of gateway-wide deployments.
    pub global_policy: UrlPolicy,
    pub sockets: Arc<dyn SocketDialer>,
    pub prices: Arc<dyn PriceLookup>,
    pub clock: Arc<dyn Clock>,
    pub ids: Arc<dyn IdGen>,
}

pub struct OpenAiFamilies {
    pub(crate) flavor: Flavor,
    pub(crate) deps: OpenAiDeps,
}

impl OpenAiFamilies {
    pub fn new(flavor: Flavor, deps: OpenAiDeps) -> OpenAiFamilies {
        OpenAiFamilies { flavor, deps }
    }

    pub(crate) fn boundary(&self) -> String {
        format!("litellm-{}", self.deps.ids.ulid())
    }

    /// Every family this adapter serves (vector stores only for `PgVector`). Chat, messages,
    /// responses, completions and embeddings are not served here: a call of those on a deployment
    /// of this provider is not routable.
    pub fn ports(self) -> ProviderPorts {
        let adapter = Arc::new(self);
        if adapter.flavor == Flavor::PgVector {
            return ProviderPorts {
                chat: None,
                messages: None,
                responses: None,
                completions: None,
                embeddings: None,
                count_tokens: None,
                models: None,
                families: FamilyPorts {
                    vector_stores: Some(Arc::clone(&adapter) as Arc<dyn VectorStoresProvider>),
                    ..FamilyPorts::default()
                },
                bound: adapter,
            };
        }
        ProviderPorts {
            chat: None,
            messages: None,
            responses: None,
            completions: None,
            embeddings: None,
            count_tokens: None,
            models: None,
            families: FamilyPorts {
                images: Some(Arc::clone(&adapter) as Arc<dyn ImagesProvider>),
                audio: Some(Arc::clone(&adapter) as Arc<dyn AudioProvider>),
                moderations: Some(Arc::clone(&adapter) as Arc<dyn ModerationsProvider>),
                decisions: Some(Arc::clone(&adapter) as Arc<dyn DecisionsProvider>),
                video: Some(Arc::clone(&adapter) as Arc<dyn VideoProvider>),
                realtime: Some(Arc::clone(&adapter) as Arc<dyn RealtimeProvider>),
                files: Some(Arc::clone(&adapter) as Arc<dyn FilesProvider>),
                batches: Some(Arc::clone(&adapter) as Arc<dyn BatchesProvider>),
                fine_tuning: Some(Arc::clone(&adapter) as Arc<dyn FineTuningProvider>),
                assistants: Some(Arc::clone(&adapter) as Arc<dyn AssistantsProvider>),
                containers: Some(Arc::clone(&adapter) as Arc<dyn ContainersProvider>),
                evals: Some(Arc::clone(&adapter) as Arc<dyn EvalsProvider>),
                vector_stores: Some(Arc::clone(&adapter) as Arc<dyn VectorStoresProvider>),
                ..FamilyPorts::default()
            },
            bound: adapter,
        }
    }
}

impl Provider for OpenAiFamilies {
    fn id(&self) -> ProviderId {
        ProviderId(self.flavor.id().to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        let served: &[Protocol] = match self.flavor {
            Flavor::PgVector => &[],
            Flavor::OpenAi | Flavor::Azure => &[
                Protocol::ImageGeneration,
                Protocol::ImageEdit,
                Protocol::ImageVariation,
                Protocol::Transcription,
                Protocol::Translation,
                Protocol::Speech,
                Protocol::Moderations,
                Protocol::Decisions,
            ],
        };
        let native: ProtocolSet = served.iter().copied().collect();
        let usage_source: BTreeMap<Protocol, UsageSource> = native
            .iter()
            .map(|protocol| (protocol, UsageSource::Upstream))
            .collect();
        Capabilities {
            native,
            params: ParamMatrix::default(),
            usage_source,
            max_batch: None,
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }

    /// OpenAI's own statuses; the sidecar documents none.
    fn proven_zero_statuses(&self, _: &DeploymentView<'_>) -> BTreeSet<u16> {
        match self.flavor {
            Flavor::PgVector => BTreeSet::new(),
            Flavor::OpenAi | Flavor::Azure => PROVEN_ZERO.into_iter().collect(),
        }
    }

    /// The sidecar takes the key as a Bearer token; OpenAI and Azure take theirs from their specs.
    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        match self.flavor {
            Flavor::PgVector => Some(ResolvedCredentials::Header {
                name: AUTHORIZATION,
                value: SecretValue::new(format!("Bearer {}", key.expose())),
            }),
            Flavor::OpenAi | Flavor::Azure => None,
        }
    }
}

/// What one call needs besides its request.
pub(crate) struct Ctx<'a> {
    pub d: &'a DeploymentView<'a>,
    pub credentials: &'a ResolvedCredentials,
    pub client_version: Option<String>,
    pub route: PodRoute<'a>,
    pub timeouts: Timeouts,
    pub budget: Instant,
}

impl<'a> Ctx<'a> {
    pub fn of<R>(call: &Call<'a, R>) -> Ctx<'a> {
        Ctx {
            d: call.deployment,
            credentials: call.credentials,
            client_version: call.client_headers.api_version.clone(),
            route: PodRoute::of(call),
            timeouts: call.timeouts,
            budget: call.request_budget,
        }
    }

    /// A call that is not an attempt of a request: default limits and no session.
    pub fn bare(d: &'a DeploymentView<'a>, credentials: &'a ResolvedCredentials) -> Ctx<'a> {
        let timeouts = Timeouts::default();
        Ctx {
            d,
            credentials,
            client_version: None,
            route: PodRoute {
                session: None,
                attempt_index: 0,
            },
            timeouts,
            budget: Instant::now()
                .checked_add(timeouts.total_non_stream)
                .unwrap_or_else(Instant::now),
        }
    }
}

pub(crate) enum Payload {
    Empty,
    Json(Bytes),
    Form(HeaderValue, Bytes),
}

/// One request below the API root.
pub(crate) struct Spec {
    method: Method,
    segments: Vec<String>,
    query: Vec<(&'static str, String)>,
    model_scoped: bool,
    payload: Payload,
    accept: &'static str,
}

impl Spec {
    fn new(method: Method, segments: &[&str]) -> Spec {
        Spec {
            method,
            segments: segments.iter().map(|s| (*s).to_owned()).collect(),
            query: Vec::new(),
            model_scoped: false,
            payload: Payload::Empty,
            accept: JSON,
        }
    }

    pub fn get(segments: &[&str]) -> Spec {
        Spec::new(Method::GET, segments)
    }

    pub fn post(segments: &[&str]) -> Spec {
        Spec::new(Method::POST, segments)
    }

    pub fn delete(segments: &[&str]) -> Spec {
        Spec::new(Method::DELETE, segments)
    }

    pub fn json<T: Serialize>(mut self, body: &T) -> Result<Spec, UpstreamError> {
        let bytes = serde_json::to_vec(body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        self.payload = Payload::Json(Bytes::from(bytes));
        Ok(self)
    }

    pub fn form(mut self, content_type: HeaderValue, body: Bytes) -> Spec {
        self.payload = Payload::Form(content_type, body);
        self
    }

    pub fn query(mut self, name: &'static str, value: impl Into<String>) -> Spec {
        self.query.push((name, value.into()));
        self
    }

    fn is_assistants_beta(&self) -> bool {
        matches!(
            self.segments.first().map(String::as_str),
            Some("assistants" | "threads")
        )
    }

    pub fn events(mut self) -> Spec {
        self.accept = EVENT_STREAM;
        self
    }

    pub fn model_scoped(mut self) -> Spec {
        self.model_scoped = true;
        self
    }

    pub fn any_content(mut self) -> Spec {
        self.accept = "*/*";
        self
    }
}

impl OpenAiFamilies {
    /// The API root of a deployment: its base URL, and below it `openai/v1` on Azure.
    pub(crate) fn root(&self, d: &DeploymentView<'_>) -> Result<Url, UpstreamError> {
        let mut url = d.base_url.clone();
        url.set_query(None);
        url.set_fragment(None);
        {
            let mut path = url
                .path_segments_mut()
                .map_err(|()| refused(UpstreamErrorClass::Server))?;
            path.pop_if_empty();
            match self.flavor {
                Flavor::Azure => {
                    path.extend(AZURE_PREFIX);
                }
                Flavor::PgVector => {
                    path.extend(PG_VECTOR_PREFIX);
                }
                Flavor::OpenAi => {}
            }
        }
        Ok(url)
    }

    fn url(&self, ctx: &Ctx<'_>, spec: &Spec) -> Result<Url, UpstreamError> {
        let deployment_scoped = self.flavor == Flavor::Azure && spec.model_scoped;
        let mut url = if deployment_scoped {
            let mut url = azure::base_url(
                ctx.d,
                Target::Deployment,
                ctx.credentials,
                ctx.client_version.as_deref(),
            )?;
            url.set_fragment(None);
            url
        } else {
            self.root(ctx.d)?
        };
        url.path_segments_mut()
            .map_err(|()| refused(UpstreamErrorClass::Server))?
            .extend(&spec.segments);
        {
            let mut query = url.query_pairs_mut();
            if self.flavor == Flavor::Azure
                && !deployment_scoped
                && let Some(version) = ctx.d.provider_params.get(API_VERSION_PARAM)
            {
                query.append_pair(API_VERSION_QUERY, version);
            }
            for (name, value) in &spec.query {
                query.append_pair(name, value);
            }
        }
        if url.query() == Some("") {
            url.set_query(None);
        }
        Ok(url)
    }

    pub(crate) fn authorize(
        headers: &mut HeaderMap,
        url: &mut Url,
        credentials: &ResolvedCredentials,
    ) -> Result<(), UpstreamError> {
        if matches!(credentials, ResolvedCredentials::AzureAd(_)) && !azure::ad_host_allowed(url) {
            tracing::error!("azure_ad_token_host_refused");
            return Err(refused(UpstreamErrorClass::Server));
        }
        match credentials {
            ResolvedCredentials::Header { name, value } => {
                let mut value = HeaderValue::from_str(value.expose())
                    .map_err(|_| refused(UpstreamErrorClass::Auth))?;
                value.set_sensitive(true);
                headers.insert(name.clone(), value);
            }
            ResolvedCredentials::AzureAd(token) => {
                let mut value = HeaderValue::from_str(&format!("Bearer {}", token.expose()))
                    .map_err(|_| refused(UpstreamErrorClass::Auth))?;
                value.set_sensitive(true);
                headers.insert(AUTHORIZATION, value);
            }
            ResolvedCredentials::Query { name, value } => {
                url.query_pairs_mut().append_pair(name, value.expose());
            }
            ResolvedCredentials::AwsSigV4(_)
            | ResolvedCredentials::OciSignature(_)
            | ResolvedCredentials::GcpToken(_)
            | ResolvedCredentials::None => return Err(refused(UpstreamErrorClass::Auth)),
        }
        Ok(())
    }

    fn prepare(
        &self,
        ctx: &Ctx<'_>,
        spec: Spec,
    ) -> Result<(Transport, http::Request<Bytes>), UpstreamError> {
        let mut url = self.url(ctx, &spec)?;
        let mut headers = HeaderMap::new();
        headers.insert(ACCEPT, HeaderValue::from_static(spec.accept));
        if spec.is_assistants_beta() {
            headers.insert(
                HeaderName::from_static(BETA_HEADER),
                HeaderValue::from_static(ASSISTANTS_BETA),
            );
        }
        let body = match spec.payload {
            Payload::Empty => Bytes::new(),
            Payload::Json(bytes) => {
                headers.insert(CONTENT_TYPE, HeaderValue::from_static(JSON));
                bytes
            }
            Payload::Form(content_type, bytes) => {
                headers.insert(CONTENT_TYPE, content_type);
                bytes
            }
        };
        Self::authorize(&mut headers, &mut url, ctx.credentials)?;
        let request = build_request(spec.method, &url, headers, body)?;
        let transport = Transport::new(
            self.deps.http.clone(),
            self.deps.global_policy.clone(),
            ctx.d,
            ctx.route,
        )?;
        Ok((transport, request))
    }

    pub(crate) async fn bytes(
        &self,
        ctx: &Ctx<'_>,
        spec: Spec,
    ) -> Result<(HeaderMap, Bytes), UpstreamError> {
        let (transport, request) = self.prepare(ctx, spec)?;
        body_of(
            &transport,
            request,
            &ctx.timeouts,
            ctx.budget,
            self.deps.clock.now(),
            &[],
        )
        .await
    }

    pub(crate) async fn json<R: DeserializeOwned>(
        &self,
        ctx: &Ctx<'_>,
        spec: Spec,
    ) -> Result<R, UpstreamError> {
        let (_, body) = self.bytes(ctx, spec).await?;
        parse_json(&body)
    }

    pub(crate) async fn open(
        &self,
        ctx: &Ctx<'_>,
        spec: Spec,
    ) -> Result<(OutboundResponse, Instant), UpstreamError> {
        let (transport, request) = self.prepare(ctx, spec)?;
        open_stream(
            &transport,
            request,
            &ctx.timeouts,
            ctx.budget,
            self.deps.clock.now(),
            &[],
        )
        .await
    }

    /// A 404 on a delete means the resource is already gone.
    pub(crate) async fn remove(
        &self,
        ctx: &Ctx<'_>,
        segments: &[&str],
    ) -> Result<DeleteOutcome, UpstreamError> {
        match self.bytes(ctx, Spec::delete(segments)).await {
            Ok(_) => Ok(DeleteOutcome::Deleted),
            Err(err) if err.status == Some(404) => Ok(DeleteOutcome::AlreadyGone),
            Err(err) => Err(err),
        }
    }

    /// A 409 on a cancel means the job already ended.
    pub(crate) async fn abort(
        &self,
        ctx: &Ctx<'_>,
        segments: &[&str],
    ) -> Result<CancelAck, UpstreamError> {
        match self.bytes(ctx, Spec::post(segments)).await {
            Ok(_) => Ok(CancelAck::Accepted),
            Err(err) if err.status == Some(409) => Ok(CancelAck::AlreadyTerminal),
            Err(err) => Err(err),
        }
    }

    /// A 404 on a poll means the upstream no longer has the job.
    pub(crate) async fn poll<S: DeserializeOwned>(
        &self,
        ctx: &Ctx<'_>,
        segments: &[&str],
        phase: fn(S) -> JobPoll<S>,
    ) -> Result<JobPoll<S>, UpstreamError> {
        match self.json::<S>(ctx, Spec::get(segments)).await {
            Ok(status) => Ok(phase(status)),
            Err(err) if err.status == Some(404) => Ok(JobPoll::NotFound),
            Err(err) => Err(err),
        }
    }

    /// The body of a download, streamed as it arrives.
    pub(crate) async fn download(
        &self,
        ctx: &Ctx<'_>,
        spec: Spec,
    ) -> Result<BoxStream<'static, Result<Bytes, UpstreamError>>, UpstreamError> {
        let (response, first_by) = self.open(ctx, spec.any_content()).await?;
        let chunks = response
            .into_stream()
            .map(|chunk| chunk.map_err(|err| after_send(&err)));
        Ok(stream_by(chunks, first_by, ctx.timeouts.idle, |_| true).boxed())
    }

    /// A server-sent stream whose events `parse` reads. The stream ends with the usage of its
    /// terminal event; one that ends without a terminal event was cut.
    pub(crate) async fn sse<C: Send + 'static>(
        &self,
        ctx: &Ctx<'_>,
        spec: Spec,
        parse: fn(&str) -> Result<Parsed<C>, UpstreamError>,
    ) -> Result<BoxStream<'static, Result<StreamItem<C>, UpstreamError>>, UpstreamError> {
        let (response, first_by) = self.open(ctx, spec.events()).await?;
        let events = sse_items(response, parse);
        Ok(stream_by(events, first_by, ctx.timeouts.idle, |item| {
            matches!(item, StreamItem::Event(_))
        })
        .boxed())
    }

    /// [`OpenAiFamilies::sse`] for a stream whose events carry a name the parser reads.
    pub(crate) async fn sse_named<C: Send + 'static>(
        &self,
        ctx: &Ctx<'_>,
        spec: Spec,
        parse: fn(Option<&str>, &str) -> Result<Parsed<C>, UpstreamError>,
    ) -> Result<BoxStream<'static, Result<StreamItem<C>, UpstreamError>>, UpstreamError> {
        let (response, first_by) = self.open(ctx, spec.events()).await?;
        let events = sse_named_items(response, parse);
        Ok(stream_by(events, first_by, ctx.timeouts.idle, |item| {
            matches!(item, StreamItem::Event(_))
        })
        .boxed())
    }
}

pub(crate) use litellm_infra_providers_core::form::MAX_UPLOAD_BYTES;

impl OpenAiFamilies {
    /// A multipart request: `fields` as text fields, then the file parts.
    pub(crate) fn multipart<T: Serialize>(
        &self,
        segments: &[&str],
        fields: &T,
        parts: &[FilePart],
    ) -> Result<Spec, UpstreamError> {
        let form = Form::new(&self.boundary())
            .fields(fields)
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        let (content_type, body) = parts
            .iter()
            .fold(form, |form, part| form.file(part))
            .finish()?;
        Ok(Spec::post(segments).form(content_type, body))
    }
}

pub(crate) fn created<V>(id: &str, view: V) -> Created<V> {
    Created {
        reference: ProviderResourceRef::new(id),
        view,
    }
}

/// A job reference that carries its parent: `{parent}:{child}`. The ids are the upstream's own
/// and never contain `:`.
pub(crate) fn nested_ref(parent: &str, child: &str) -> ProviderJobRef {
    ProviderJobRef::nested(parent, child)
}

pub(crate) fn split_ref(job: &ProviderJobRef) -> Result<(&str, &str), UpstreamError> {
    job.expose()
        .split_once(litellm_ports::provider::NESTED_SEPARATOR)
        .ok_or_else(|| refused(UpstreamErrorClass::Server))
}
