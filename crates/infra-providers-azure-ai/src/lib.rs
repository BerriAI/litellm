#![deny(warnings)]
#![forbid(unsafe_code)]
//! Azure AI Foundry provider adapter (design §7.3.8 #3). A deployment's model picks the wire
//! shape: Claude models speak Anthropic Messages (and the free `count_tokens`) under `/anthropic`,
//! every other model speaks the OpenAI chat and embeddings shape under `/models`. The model family also picks the endpoints beyond chat: Responses, gpt-image images, Cohere rerank and Mistral OCR (`family_protocols`), anything else is refused. Each shape is
//! the compat adapter of its own spec, so request matrix, parsing, usage, cost bound and the client
//! media gate are the shared engine's. This crate adds addressing, the credential forms and the
//! Azure AD host pin. A protocol of the other shape is not native: the pipeline bridges it.

use std::collections::BTreeSet;
use std::sync::{Arc, OnceLock};

use futures_util::future::BoxFuture;
use http::HeaderName;
use http::header::AUTHORIZATION;
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::decisions::ir::IrResponse;
use litellm_domain::passthrough::provider::valid_azure_deployment;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
use litellm_infra_cloud_auth::CloudAuthError;
use litellm_infra_cloud_auth::azure::AzureAuth;
pub use litellm_infra_providers_core::adapter::BuildError;
use litellm_infra_providers_core::adapter::{CompatAdapter, CompatDeps, build_builtin};
use litellm_infra_providers_core::azure_hosts::{COGNITIVE_SERVICES_SCOPE, ad_host_allowed};
use litellm_infra_providers_core::quirks::QuirkRegistry;
use litellm_ports::decisions::{DecisionsCall, DecisionsCaps, DecisionsProvider};
use litellm_ports::provider::{
    BetaPlacements, Call, CallResult, Capabilities, ChatProvider, CostBoundProvider,
    CountTokensProvider, DeploymentView, EmbeddingsProvider, FamilyPorts, FrozenRequest,
    ImageStreamEvent, ImagesProvider, MessagesProvider, ModelListingProvider, OcrProvider,
    Protocol, ProtocolSet, Provider, ProviderId, ProviderPorts, RerankProvider,
    ResolvedCredentials, ResponsesProvider, UnaryResult, Upload, UpstreamError,
    VectorStoresProvider, upstream_model_of,
};
use litellm_protocol::{chat, embeddings, images, messages, ocr, rerank, responses};
use litellm_util::secret::SecretValue;
use url::Url;

pub mod agents;
mod doc_intelligence;
mod listing;
pub mod vector_stores;

pub const PROVIDER_ID: &str = "azure_ai";
pub const DEFAULT_API_VERSION: &str = "2024-05-01-preview";
const CHAT_SPEC: &str = include_str!("../specs/azure_ai.toml");
const CLAUDE_SPEC: &str = include_str!("../specs/azure_ai_claude.toml");
const SERVICES_SPEC: &str = include_str!("../specs/azure_ai_services.toml");
const COMPLETION_TOKENS_SPEC: &str = include_str!("../specs/azure_ai_max_completion_tokens.toml");
const COHERE_EMBED_PREFIX: &str = "cohere-embed";
pub const COHERE_EMBED_MAX_BATCH: u32 = 96;
pub const DEFAULT_IMAGES_API_VERSION: &str = "2025-04-01-preview";
pub const DEFAULT_RESPONSES_API_VERSION: &str = "preview";
const IMAGES_VERSION_KEY: &str = "images_api_version";
const RESPONSES_VERSION_KEY: &str = "responses_api_version";
const GPT_IMAGE_PREFIX: &str = "gpt-image";
const COHERE_RERANK_PREFIX: &str = "cohere-rerank";
const MISTRAL_OCR_PREFIX: &str = "mistral-document-ai";
const MICROSOFT_DECISION_PREFIX: &str = "microsoft-decision";
/// The routes a Foundry base URL may end in; decisions are called at the resource root.
const DECISIONS_ROUTES: [&str; 4] = ["/openai/v1", "/openai", "/models", "/v1"];
const PROJECT_ROUTE: &str = "/api/projects/";
const VERSION_KEY: &str = "api_version";
const API_VERSION_PARAM: &str = "api-version";
const API_KEY_HEADER: &str = "api-key";
const FOUNDRY_SUFFIX: &str = ".services.ai.azure.com";
const API_KEY_HOST_SUFFIXES: [&str; 2] = [FOUNDRY_SUFFIX, ".openai.azure.com"];
const MODELS_ROUTE: &str = "/models";
const ANTHROPIC_ROUTE: &str = "/anthropic";
const CLAUDE_PREFIX: &str = "claude";
const BEARER_PREFIX: &str = "Bearer ";
const NO_OWN_IDENTITY: &str =
    "an organization's azure ai deployment has no azure identity of its own";

/// The wire shape a model speaks on Foundry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    Chat,
    Messages,
}

/// Claude models take the Anthropic shape, every other model the OpenAI shape.
pub fn shape_of(model: &str) -> Shape {
    if model.to_ascii_lowercase().starts_with(CLAUDE_PREFIX) {
        Shape::Messages
    } else {
        Shape::Chat
    }
}

fn shape_of_deployment(d: &DeploymentView<'_>) -> Shape {
    shape_of(&upstream_model_of(d.row, d.captured_model))
}

/// Whether a model takes `max_completion_tokens` instead of `max_tokens`: the o-series and the gpt
/// families from gpt-5 on, so a later name of those families gets the current behavior.
pub fn takes_max_completion_tokens(model: &str) -> bool {
    let model = model.to_ascii_lowercase();
    let digits = |rest: &str| {
        rest.chars()
            .take_while(char::is_ascii_digit)
            .collect::<String>()
    };
    let o_series = model
        .strip_prefix('o')
        .is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit()));
    let new_gpt = model
        .strip_prefix("gpt-")
        .and_then(|rest| digits(rest).parse::<u32>().ok())
        .is_some_and(|major| major >= 5);
    o_series || new_gpt
}

fn takes_max_completion_tokens_deployment(d: &DeploymentView<'_>) -> bool {
    takes_max_completion_tokens(&upstream_model_of(d.row, d.captured_model))
}

fn is_cohere_embed(model: &str) -> bool {
    model.to_ascii_lowercase().starts_with(COHERE_EMBED_PREFIX)
}

fn sold_by_azure(model: &str) -> bool {
    let o_series = model
        .strip_prefix('o')
        .and_then(|rest| rest.chars().next())
        .is_some_and(|c| c.is_ascii_digit());
    (model.starts_with("gpt-") && !model.starts_with("gpt-oss"))
        || o_series
        || model.starts_with("codex")
        || model.starts_with("computer-use")
}

/// The endpoints beyond chat, messages and embeddings that a model family serves. gpt-image takes
/// the Azure OpenAI image wire, Cohere rerank and Mistral document models their provider
/// routes, and Responses is for the models Azure sells. Any other family serves none of them.
pub fn family_protocols(model: &str) -> ProtocolSet {
    let model = model.to_ascii_lowercase();
    if model.starts_with(GPT_IMAGE_PREFIX) {
        [Protocol::ImageGeneration, Protocol::ImageEdit]
            .into_iter()
            .collect()
    } else if model.starts_with(COHERE_RERANK_PREFIX) {
        ProtocolSet::EMPTY.with(Protocol::Rerank)
    } else if model.starts_with(MISTRAL_OCR_PREFIX) || doc_intelligence::serves(&model) {
        ProtocolSet::EMPTY.with(Protocol::Ocr)
    } else if model.starts_with(MICROSOFT_DECISION_PREFIX) {
        ProtocolSet::EMPTY.with(Protocol::Decisions)
    } else if sold_by_azure(&model) {
        ProtocolSet::EMPTY.with(Protocol::Responses)
    } else {
        ProtocolSet::EMPTY
    }
}

fn is_doc_intelligence(d: &DeploymentView<'_>) -> bool {
    doc_intelligence::serves(&upstream_model_of(d.row, d.captured_model).to_ascii_lowercase())
}

fn family_of_deployment(d: &DeploymentView<'_>) -> ProtocolSet {
    family_protocols(&upstream_model_of(d.row, d.captured_model))
}

/// Neither spec names a hook: the shared engine's media gate and parameter matrix are all they need.
static NO_QUIRKS: QuirkRegistry = phf::phf_map! {};

fn refused(class: UpstreamErrorClass) -> UpstreamError {
    UpstreamError {
        class,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    }
}

fn host_has_suffix(url: &Url, suffixes: &[&str]) -> bool {
    url.host_str().is_some_and(|host| {
        let host = host.to_ascii_lowercase();
        suffixes.iter().any(|suffix| host.ends_with(suffix))
    })
}

/// A gateway-issued Azure AD token goes only to an Azure AI or Azure OpenAI resource over https.
fn pin_token_host(
    d: &DeploymentView<'_>,
    credentials: &ResolvedCredentials,
) -> Result<(), UpstreamError> {
    if matches!(credentials, ResolvedCredentials::AzureAd(_)) && !ad_host_allowed(d.base_url) {
        tracing::error!(deployment = %d.row.id, "azure_ai_token_host_refused");
        return Err(refused(UpstreamErrorClass::Server));
    }
    Ok(())
}

fn bearer(token: &SecretValue) -> ResolvedCredentials {
    ResolvedCredentials::Header {
        name: AUTHORIZATION,
        value: SecretValue::new(format!("{BEARER_PREFIX}{}", token.expose())),
    }
}

fn is_api_key(name: &HeaderName) -> bool {
    name.as_str() == API_KEY_HEADER
}

/// OpenAI shape: the key stays `api-key` on Azure hosts, any other host takes a bearer token.
pub fn chat_credentials(
    base: &Url,
    credentials: &ResolvedCredentials,
) -> Option<ResolvedCredentials> {
    match credentials {
        ResolvedCredentials::AzureAd(token) => Some(bearer(token)),
        ResolvedCredentials::Header { name, value }
            if is_api_key(name) && !host_has_suffix(base, &API_KEY_HOST_SUFFIXES) =>
        {
            Some(bearer(value))
        }
        _ => None,
    }
}

/// Anthropic shape: the key is `x-api-key`, an Azure AD token a bearer.
pub fn claude_credentials(credentials: &ResolvedCredentials) -> Option<ResolvedCredentials> {
    match credentials {
        ResolvedCredentials::AzureAd(token) => Some(bearer(token)),
        ResolvedCredentials::Header { name, value } if is_api_key(name) => {
            Some(ResolvedCredentials::Header {
                name: HeaderName::from_static("x-api-key"),
                value: value.clone(),
            })
        }
        _ => None,
    }
}

/// The base URL of the OpenAI shape: the Foundry `/models` route with its `api-version`.
pub fn chat_base(d: &DeploymentView<'_>) -> Url {
    let mut url = d.base_url.clone();
    let foundry = host_has_suffix(&url, &[FOUNDRY_SUFFIX]);
    let root = url.path().trim_end_matches('/').to_owned();
    if foundry && !root.ends_with(MODELS_ROUTE) {
        url.set_path(&format!("{root}{MODELS_ROUTE}"));
    }
    let configured = d.provider_params.get(VERSION_KEY).map(String::as_str);
    let version = configured.or(foundry.then_some(DEFAULT_API_VERSION));
    url.set_query(None);
    if let Some(version) = version {
        url.query_pairs_mut()
            .append_pair(API_VERSION_PARAM, version);
    }
    url
}

/// The base URL of the Anthropic shape: the resource root, the spec adds `/anthropic/v1/...`.
pub fn claude_base(d: &DeploymentView<'_>) -> Url {
    let mut url = d.base_url.clone();
    let root = url.path().trim_end_matches('/');
    let root = root
        .strip_suffix(ANTHROPIC_ROUTE)
        .unwrap_or(root)
        .to_owned();
    url.set_path(&root);
    url.set_query(None);
    url
}

/// The resource root without the `/models` or `/anthropic` route and without a query.
pub fn resource_base(d: &DeploymentView<'_>) -> Url {
    let mut url = d.base_url.clone();
    let path = url.path().trim_end_matches('/');
    let root = [MODELS_ROUTE, ANTHROPIC_ROUTE]
        .iter()
        .find_map(|route| path.strip_suffix(route))
        .unwrap_or(path)
        .to_owned();
    url.set_path(&root);
    url.set_query(None);
    url
}

/// The base URL of decisions: the resource root, without a trailing `/api/projects/{project}` and
/// without one of the Foundry routes `/openai/v1`, `/openai`, `/models` or `/v1` before it, and
/// without a query; the spec adds `/providers/microsoft/v1/systemone`.
pub fn decisions_base(d: &DeploymentView<'_>) -> Url {
    let mut url = d.base_url.clone();
    let path = url.path().trim_end_matches('/');
    let route_free = DECISIONS_ROUTES
        .iter()
        .find_map(|route| path.strip_suffix(route))
        .unwrap_or(path);
    let root = match route_free.rsplit_once(PROJECT_ROUTE) {
        Some((resource, project)) if !project.is_empty() && !project.contains('/') => resource,
        _ => route_free,
    }
    .to_owned();
    url.set_path(&root);
    url.set_query(None);
    url
}

fn versioned(mut url: Url, path: &str, version: &str) -> Url {
    let root = url.path().trim_end_matches('/').to_owned();
    url.set_path(&format!("{root}{path}"));
    url.query_pairs_mut()
        .append_pair(API_VERSION_PARAM, version);
    url
}

/// The base URL of Responses: `{resource}/openai/v1` with its `api-version`.
pub fn responses_base(d: &DeploymentView<'_>) -> Url {
    let version = d
        .provider_params
        .get(RESPONSES_VERSION_KEY)
        .map_or(DEFAULT_RESPONSES_API_VERSION, String::as_str);
    versioned(resource_base(d), "/openai/v1", version)
}

/// The base URL of gpt-image calls: below the deployment, `{resource}/openai/deployments/{model}`.
pub fn images_base(d: &DeploymentView<'_>) -> Result<Url, UpstreamError> {
    let model = upstream_model_of(d.row, d.captured_model);
    if !valid_azure_deployment(&model) {
        tracing::error!(deployment = %d.row.id, "azure_ai_deployment_name_invalid");
        return Err(refused(UpstreamErrorClass::Server));
    }
    let version = d
        .provider_params
        .get(IMAGES_VERSION_KEY)
        .map_or(DEFAULT_IMAGES_API_VERSION, String::as_str);
    Ok(versioned(
        resource_base(d),
        &format!("/openai/deployments/{model}"),
        version,
    ))
}

macro_rules! retarget {
    ($call:ident, $base:expr, $mapped:expr, $adapter:expr, $method:ident) => {{
        let Call {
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
        } = $call;
        let base = $base;
        let view = DeploymentView {
            base_url: &base,
            ..*deployment
        };
        let mapped: Option<ResolvedCredentials> = $mapped;
        $adapter
            .$method(Call {
                request,
                deployment: &view,
                credentials: mapped.as_ref().unwrap_or(credentials),
                timeouts,
                request_budget,
                cancel,
                span,
                attempt_index,
                session_id,
                client_headers,
            })
            .await
    }};
}

macro_rules! guard {
    ($call:ident, $shape:expr) => {
        if shape_of_deployment($call.deployment) != $shape {
            return Err(refused(UpstreamErrorClass::BadRequest));
        }
        pin_token_host($call.deployment, $call.credentials)?;
    };
}

macro_rules! guard_family {
    ($call:ident, $protocol:expr) => {
        if !family_of_deployment($call.deployment).contains($protocol) {
            return Err(refused(UpstreamErrorClass::BadRequest));
        }
        pin_token_host($call.deployment, $call.credentials)?;
    };
}

pub struct AzureAiAdapter {
    chat: Arc<CompatAdapter>,
    chat_completion_tokens: Arc<CompatAdapter>,
    claude: CompatAdapter,
    services: Arc<CompatAdapter>,
    doc_intelligence: doc_intelligence::DocIntelligence,
    listing: litellm_infra_providers_core::send::Sender,
    search: vector_stores::AzureSearch,
    host: OnceLock<Arc<AzureAuth>>,
}

impl AzureAiAdapter {
    pub fn new(deps: &CompatDeps) -> Result<AzureAiAdapter, BuildError> {
        Ok(AzureAiAdapter {
            chat: Arc::new(build_builtin(CHAT_SPEC, &[], deps, &NO_QUIRKS)?),
            chat_completion_tokens: Arc::new(build_builtin(
                COMPLETION_TOKENS_SPEC,
                &[],
                deps,
                &NO_QUIRKS,
            )?),
            claude: build_builtin(CLAUDE_SPEC, &[], deps, &NO_QUIRKS)?,
            services: Arc::new(build_builtin(SERVICES_SPEC, &[], deps, &NO_QUIRKS)?),
            doc_intelligence: doc_intelligence::DocIntelligence::new(deps),
            listing: listing::sender(deps),
            search: vector_stores::AzureSearch::new(deps),
            host: OnceLock::new(),
        })
    }

    /// `key` as the provider's api-key credential.
    pub fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        self.chat.credentials_for(None, key)
    }

    /// An Azure AD token of the host's own identity, for a gateway-wide deployment only: a
    /// deployment that belongs to an organization never borrows the gateway's identity.
    pub async fn host_credentials(
        &self,
        org_owned: bool,
    ) -> Result<ResolvedCredentials, CloudAuthError> {
        if org_owned {
            tracing::error!("an organization's azure ai deployment has no credential of its own");
            return Err(CloudAuthError::Credentials(NO_OWN_IDENTITY.to_owned()));
        }
        let auth = match self.host.get() {
            Some(auth) => Arc::clone(auth),
            None => {
                let created = Arc::new(AzureAuth::default_chain()?);
                Arc::clone(self.host.get_or_init(|| created))
            }
        };
        auth.token(COGNITIVE_SERVICES_SCOPE)
            .await
            .map(ResolvedCredentials::AzureAd)
    }

    /// This adapter sending the `anthropic-beta` header of Claude calls as `betas` places the
    /// requested betas for `azure_ai` (design §8.23.19); without a catalog no beta is sent.
    pub fn with_betas(mut self, betas: Arc<dyn BetaPlacements>) -> AzureAiAdapter {
        self.claude = self.claude.with_betas(PROVIDER_ID, betas);
        self
    }

    pub fn ports(self) -> ProviderPorts {
        let adapter = Arc::new(self);
        ProviderPorts {
            chat: Some(Arc::clone(&adapter) as Arc<dyn ChatProvider>),
            messages: Some(Arc::clone(&adapter) as Arc<dyn MessagesProvider>),
            responses: Some(Arc::clone(&adapter) as Arc<dyn ResponsesProvider>),
            completions: None,
            embeddings: Some(Arc::clone(&adapter) as Arc<dyn EmbeddingsProvider>),
            count_tokens: Some(Arc::clone(&adapter) as Arc<dyn CountTokensProvider>),
            models: Some(Arc::clone(&adapter) as Arc<dyn ModelListingProvider>),
            families: FamilyPorts {
                images: Some(Arc::clone(&adapter) as Arc<dyn ImagesProvider>),
                rerank: Some(Arc::clone(&adapter) as Arc<dyn RerankProvider>),
                ocr: Some(Arc::clone(&adapter) as Arc<dyn OcrProvider>),
                decisions: Some(Arc::clone(&adapter) as Arc<dyn DecisionsProvider>),
                vector_stores: Some(Arc::clone(&adapter) as Arc<dyn VectorStoresProvider>),
                ..FamilyPorts::default()
            },
            bound: adapter,
        }
    }

    fn inner(&self, d: &DeploymentView<'_>) -> &CompatAdapter {
        match shape_of_deployment(d) {
            Shape::Chat if takes_max_completion_tokens_deployment(d) => {
                &self.chat_completion_tokens
            }
            Shape::Chat => &self.chat,
            Shape::Messages => &self.claude,
        }
    }
}

impl Provider for AzureAiAdapter {
    fn credentials_for(
        &self,
        key: &litellm_util::secret::SecretValue,
    ) -> Option<ResolvedCredentials> {
        Self::credentials_for(self, key)
    }

    fn host_credentials<'a>(
        &'a self,
        d: &'a litellm_ports::config::DeploymentRow,
    ) -> Option<
        futures_util::future::BoxFuture<
            'a,
            Result<ResolvedCredentials, litellm_ports::provider::TokenSourceError>,
        >,
    > {
        Some(Box::pin(async move {
            Self::host_credentials(self, d.owner_org.is_some())
                .await
                .map_err(|error| {
                    tracing::error!(%error, "an azure ad token cannot be obtained");
                    litellm_ports::provider::TokenSourceError(
                        "an azure ad token cannot be obtained",
                    )
                })
        }))
    }

    fn id(&self) -> ProviderId {
        ProviderId(PROVIDER_ID.to_owned())
    }

    /// The keys of a protocol are the ones the spec that serves it on this deployment takes
    /// (user ruling 122).
    fn accepted_extra(
        &self,
        protocol: Protocol,
        d: &DeploymentView<'_>,
    ) -> std::collections::BTreeSet<String> {
        if family_of_deployment(d).contains(protocol) {
            self.services.accepted_extra(protocol, d)
        } else {
            self.inner(d).accepted_extra(protocol, d)
        }
    }

    fn capabilities(&self, d: &DeploymentView<'_>) -> Capabilities {
        let own = self.inner(d).capabilities(d);
        let own = if is_cohere_embed(&upstream_model_of(d.row, d.captured_model)) {
            Capabilities {
                max_batch: Some(own.max_batch.map_or(COHERE_EMBED_MAX_BATCH, |batch| {
                    batch.min(COHERE_EMBED_MAX_BATCH)
                })),
                ..own
            }
        } else {
            own
        };
        let family = family_of_deployment(d);
        if family.is_empty() {
            return own;
        }
        let extra = self.services.capabilities(d);
        let served: ProtocolSet = extra
            .native
            .iter()
            .filter(|p| family.contains(*p))
            .collect();
        let params = if d.row.protocol.as_deref() == Some("responses")
            && served.contains(Protocol::Responses)
        {
            extra.params
        } else {
            own.params
        };
        Capabilities {
            native: served.iter().fold(own.native, ProtocolSet::with),
            usage_source: own
                .usage_source
                .into_iter()
                .chain(
                    extra
                        .usage_source
                        .into_iter()
                        .filter(|(p, _)| served.contains(*p)),
                )
                .collect(),
            params,
            ..own
        }
    }

    fn proven_zero_statuses(&self, d: &DeploymentView<'_>) -> BTreeSet<u16> {
        self.inner(d).proven_zero_statuses(d)
    }
}

impl ChatProvider for AzureAiAdapter {
    fn chat<'a>(
        &'a self,
        call: Call<'a, chat::Request>,
    ) -> CallResult<'a, chat::Response, chat::Chunk> {
        Box::pin(async move {
            guard!(call, Shape::Chat);
            let base = chat_base(call.deployment);
            let mapped = chat_credentials(&base, call.credentials);
            let adapter = self.inner(call.deployment);
            retarget!(call, base, mapped, adapter, chat)
        })
    }
}

impl MessagesProvider for AzureAiAdapter {
    fn messages<'a>(
        &'a self,
        call: Call<'a, messages::Request>,
    ) -> CallResult<'a, messages::Response, messages::StreamEvent> {
        Box::pin(async move {
            guard!(call, Shape::Messages);
            let base = claude_base(call.deployment);
            let mapped = claude_credentials(call.credentials);
            retarget!(call, base, mapped, self.claude, messages)
        })
    }
}

impl CountTokensProvider for AzureAiAdapter {
    fn count_tokens<'a>(
        &'a self,
        call: Call<'a, messages::CountTokensRequest>,
    ) -> BoxFuture<'a, Result<messages::CountTokensResponse, UpstreamError>> {
        Box::pin(async move {
            guard!(call, Shape::Messages);
            let base = claude_base(call.deployment);
            let mapped = claude_credentials(call.credentials);
            retarget!(call, base, mapped, self.claude, count_tokens)
        })
    }
}

impl EmbeddingsProvider for AzureAiAdapter {
    fn embed<'a>(
        &'a self,
        call: Call<'a, embeddings::Request>,
    ) -> BoxFuture<'a, Result<(embeddings::Response, Usage), UpstreamError>> {
        Box::pin(async move {
            guard!(call, Shape::Chat);
            let base = chat_base(call.deployment);
            let mapped = chat_credentials(&base, call.credentials);
            retarget!(call, base, mapped, self.chat, embed)
        })
    }
}

impl CostBoundProvider for AzureAiAdapter {
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        if req.protocol() == Protocol::Ocr && is_doc_intelligence(d) {
            return self.doc_intelligence.bound(d, req, price);
        }
        if family_of_deployment(d).contains(req.protocol()) {
            return self.services.bound(d, req, price);
        }
        self.inner(d).bound(d, req, price)
    }
}

impl ResponsesProvider for AzureAiAdapter {
    fn responses<'a>(
        &'a self,
        call: Call<'a, responses::Request>,
    ) -> CallResult<'a, responses::Response, responses::StreamEvent> {
        Box::pin(async move {
            guard_family!(call, Protocol::Responses);
            let base = responses_base(call.deployment);
            let mapped = chat_credentials(&base, call.credentials);
            retarget!(call, base, mapped, self.services, responses)
        })
    }
}

impl ImagesProvider for AzureAiAdapter {
    fn generate<'a>(
        &'a self,
        call: Call<'a, images::GenerateRequest>,
    ) -> CallResult<'a, images::Response, ImageStreamEvent> {
        Box::pin(async move {
            guard_family!(call, Protocol::ImageGeneration);
            let base = images_base(call.deployment)?;
            let mapped = chat_credentials(&base, call.credentials);
            retarget!(call, base, mapped, self.services, generate)
        })
    }

    fn edit<'a>(
        &'a self,
        call: Call<'a, Upload<images::EditRequest>>,
    ) -> CallResult<'a, images::Response, ImageStreamEvent> {
        Box::pin(async move {
            guard_family!(call, Protocol::ImageEdit);
            let base = images_base(call.deployment)?;
            let mapped = chat_credentials(&base, call.credentials);
            retarget!(call, base, mapped, self.services, edit)
        })
    }

    fn variation<'a>(
        &'a self,
        _call: Call<'a, Upload<images::VariationRequest>>,
    ) -> UnaryResult<'a, images::Response> {
        Box::pin(async move { Err(refused(UpstreamErrorClass::BadRequest)) })
    }
}

impl RerankProvider for AzureAiAdapter {
    fn rerank<'a>(&'a self, call: Call<'a, rerank::Request>) -> UnaryResult<'a, rerank::Response> {
        Box::pin(async move {
            guard_family!(call, Protocol::Rerank);
            let base = resource_base(call.deployment);
            let mapped = chat_credentials(&base, call.credentials);
            retarget!(call, base, mapped, self.services, rerank)
        })
    }
}

impl OcrProvider for AzureAiAdapter {
    fn ocr<'a>(&'a self, call: Call<'a, ocr::Request>) -> UnaryResult<'a, ocr::Response> {
        Box::pin(async move {
            guard_family!(call, Protocol::Ocr);
            if is_doc_intelligence(call.deployment) {
                return self.doc_intelligence.ocr(call).await;
            }
            let base = resource_base(call.deployment);
            let mapped = chat_credentials(&base, call.credentials);
            retarget!(call, base, mapped, self.services, ocr)
        })
    }
}

/// The id of Azure OpenAI, `litellm_infra_providers_openai::AZURE_ID` (that crate is not a
/// dependency of this one; a test pins the two together).
const AZURE_OPENAI_ID: &str = "azure";

/// The Azure AD scope of a token minted for a deployment of `provider`: the Agent Service's for
/// `azure_ai_agents`, the Cognitive Services scope for Azure OpenAI and Azure AI. Any other
/// provider is not served an Azure AD token at all (`None`), so a service principal's token is
/// never minted for a deployment that is not Azure's.
pub fn ad_scope(provider: &str) -> Option<&'static str> {
    match provider {
        agents::PROVIDER_ID => Some(agents::AD_SCOPE),
        PROVIDER_ID | AZURE_OPENAI_ID => Some(COGNITIVE_SERVICES_SCOPE),
        _ => None,
    }
}

pub fn all(
    deps: &CompatDeps,
    betas: Arc<dyn BetaPlacements>,
) -> Result<Vec<ProviderPorts>, BuildError> {
    Ok(vec![
        AzureAiAdapter::new(deps)?.with_betas(betas).ports(),
        agents::AzureAiAgentsAdapter::new(deps).ports(),
    ])
}

impl DecisionsProvider for AzureAiAdapter {
    fn caps(&self, d: &DeploymentView<'_>) -> DecisionsCaps {
        self.services.caps(d)
    }

    fn decide<'a>(&'a self, call: Call<'a, DecisionsCall>) -> UnaryResult<'a, IrResponse> {
        Box::pin(async move {
            guard_family!(call, Protocol::Decisions);
            let base = decisions_base(call.deployment);
            let mapped = chat_credentials(&base, call.credentials);
            retarget!(call, base, mapped, self.services, decide)
        })
    }
}
