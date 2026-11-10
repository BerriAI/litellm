#![deny(warnings)]
#![forbid(unsafe_code)]
//! Azure AI Foundry provider adapter (design §7.3.8 #3). A deployment's model picks the wire
//! shape: Claude models speak Anthropic Messages (and the free `count_tokens`) under `/anthropic`,
//! every other model speaks the OpenAI chat and embeddings shape under `/models`. Each shape is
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
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
use litellm_infra_cloud_auth::CloudAuthError;
use litellm_infra_cloud_auth::azure::AzureAuth;
pub use litellm_infra_providers_core::adapter::BuildError;
use litellm_infra_providers_core::adapter::{CompatAdapter, CompatDeps, build_builtin};
use litellm_infra_providers_core::azure_hosts::{COGNITIVE_SERVICES_SCOPE, ad_host_allowed};
use litellm_infra_providers_core::quirks::QuirkRegistry;
use litellm_ports::provider::{
    Call, CallResult, Capabilities, ChatProvider, CostBoundProvider, CountTokensProvider,
    DeploymentView, EmbeddingsProvider, FamilyPorts, FrozenRequest, MessagesProvider, Provider,
    ProviderId, ProviderPorts, ResolvedCredentials, UpstreamError, upstream_model_of,
};
use litellm_protocol::{chat, embeddings, messages};
use litellm_util::secret::SecretValue;
use url::Url;

pub const PROVIDER_ID: &str = "azure_ai";
pub const DEFAULT_API_VERSION: &str = "2024-05-01-preview";
const CHAT_SPEC: &str = include_str!("../specs/azure_ai.toml");
const CLAUDE_SPEC: &str = include_str!("../specs/azure_ai_claude.toml");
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

pub struct AzureAiAdapter {
    chat: Arc<CompatAdapter>,
    claude: Arc<CompatAdapter>,
    host: OnceLock<Arc<AzureAuth>>,
}

impl AzureAiAdapter {
    pub fn new(deps: &CompatDeps) -> Result<AzureAiAdapter, BuildError> {
        Ok(AzureAiAdapter {
            chat: Arc::new(build_builtin(CHAT_SPEC, &[], deps, &NO_QUIRKS)?),
            claude: Arc::new(build_builtin(CLAUDE_SPEC, &[], deps, &NO_QUIRKS)?),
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

    pub fn ports(self) -> ProviderPorts {
        let adapter = Arc::new(self);
        ProviderPorts {
            chat: Some(Arc::clone(&adapter) as Arc<dyn ChatProvider>),
            messages: Some(Arc::clone(&adapter) as Arc<dyn MessagesProvider>),
            responses: None,
            completions: None,
            embeddings: Some(Arc::clone(&adapter) as Arc<dyn EmbeddingsProvider>),
            count_tokens: Some(Arc::clone(&adapter) as Arc<dyn CountTokensProvider>),
            models: None,
            families: FamilyPorts::default(),
            bound: adapter,
        }
    }

    fn inner(&self, d: &DeploymentView<'_>) -> &CompatAdapter {
        match shape_of_deployment(d) {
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

    fn capabilities(&self, d: &DeploymentView<'_>) -> Capabilities {
        self.inner(d).capabilities(d)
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
            retarget!(call, base, mapped, self.chat, chat)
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
        self.inner(d).bound(d, req, price)
    }
}

pub fn all(deps: &CompatDeps) -> Result<Vec<ProviderPorts>, BuildError> {
    Ok(vec![AzureAiAdapter::new(deps)?.ports()])
}
