//! `ModelListingProvider` on the Azure AI Foundry Models v1 API (design §8.4.2.4, user ruling 60
//! of 2026-12-05): `GET {resource}/openai/v1/models`, the GA "List models" operation
//! (https://learn.microsoft.com/en-us/rest/api/microsoft-foundry/azureopenai/models, API version
//! `v1`; the `api-version` query is optional and defaults to the GA `v1`, so none is sent, see
//! https://learn.microsoft.com/en-us/azure/ai-foundry/openai/api-version-lifecycle, both read
//! 2026-12-05). The answer is `{"object": "list", "data": [{"id", "created", "owned_by"}]}` in one
//! piece: the operation has no pagination, so one request is the whole list and a body larger
//! than `MAX_LIST_BYTES` is not read.
//!
//! The resource root is the deployment's own (`resource_base`, as Responses uses it) and the
//! credential is the deployment's, mapped as every OpenAI-shape call maps it
//! (`chat_credentials`): the `api-key` header on an Azure host, a bearer token elsewhere, an
//! Azure AD token as a bearer and only to an Azure host over https (`pin_token_host`). The
//! request goes through the shared `Sender`, so an organization's deployment reaches public
//! addresses only. Whose credential it is stays the resolver's: an organization's deployment
//! never gets the host identity (`AzureAiAdapter::host_credentials`).

use std::time::Instant;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::header::{ACCEPT, HeaderValue};
use http::{HeaderMap, Method};
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_infra_providers_core::adapter::CompatDeps;
use litellm_infra_providers_core::send::Sender;
use litellm_infra_providers_core::transport::PodRoute;
use litellm_ports::provider::{
    DeploymentView, ListedModel, ModelListingProvider, ResolvedCredentials, UpstreamError,
};
use serde::Deserialize;

use crate::{AzureAiAdapter, chat_credentials, pin_token_host, refused, resource_base};

const MODELS_PATH: &str = "/openai/v1/models";
/// Largest list body read.
const MAX_LIST_BYTES: usize = 4 * 1024 * 1024;
const JSON: &str = "application/json";

#[derive(Deserialize)]
struct List {
    data: Vec<Model>,
}

#[derive(Deserialize)]
struct Model {
    id: String,
    #[serde(default)]
    created: Option<i64>,
    #[serde(default)]
    owned_by: Option<String>,
}

#[derive(Deserialize)]
struct ErrorEnvelope {
    error: ErrorDetail,
}

#[derive(Deserialize)]
struct ErrorDetail {
    #[serde(default)]
    code: Option<String>,
}

/// The `error.code` of an error answer's JSON envelope.
fn provider_code(_status: u16, _headers: &HeaderMap, body: &[u8]) -> Option<String> {
    serde_json::from_slice::<ErrorEnvelope>(body)
        .ok()
        .and_then(|envelope| envelope.error.code)
}

/// The sender of the listing request.
pub(crate) fn sender(deps: &CompatDeps) -> Sender {
    Sender::new(
        deps.http.clone(),
        deps.global_policy.clone(),
        std::sync::Arc::clone(&deps.clock),
        Vec::new(),
        provider_code,
    )
}

fn sent_malformed() -> UpstreamError {
    UpstreamError {
        sent: true,
        ..refused(UpstreamErrorClass::Server)
    }
}

impl AzureAiAdapter {
    async fn list(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
    ) -> Result<Vec<ListedModel>, UpstreamError> {
        pin_token_host(d, credentials)?;
        let mut url = resource_base(d);
        let root = url.path().trim_end_matches('/').to_owned();
        url.set_path(&format!("{root}{MODELS_PATH}"));
        let mapped = chat_credentials(&url, credentials);
        let (name, value) = match mapped.as_ref().unwrap_or(credentials) {
            ResolvedCredentials::Header { name, value } => (name, value),
            _ => {
                tracing::error!(deployment = %d.row.id, "azure_ai_listing_without_a_credential");
                return Err(refused(UpstreamErrorClass::Auth));
            }
        };
        let mut secret =
            HeaderValue::from_str(value.expose()).map_err(|_| refused(UpstreamErrorClass::Auth))?;
        secret.set_sensitive(true);
        let mut headers = HeaderMap::new();
        headers.insert(name.clone(), secret);
        headers.insert(ACCEPT, HeaderValue::from_static(JSON));
        let route = PodRoute {
            session: None,
            attempt_index: 0,
        };
        let out = self
            .listing
            .request(d, route, Method::GET, &url, headers, Bytes::new())?;
        let timeouts = Timeouts::default();
        let started = Instant::now();
        let budget = started
            .checked_add(timeouts.total_non_stream)
            .unwrap_or(started);
        let bytes = self
            .listing
            .exchange(out, &timeouts, budget, MAX_LIST_BYTES)
            .await?;
        let list: List = serde_json::from_slice(&bytes).map_err(|_| sent_malformed())?;
        Ok(list
            .data
            .into_iter()
            .map(|model| ListedModel {
                id: model.id,
                created: model.created,
                owned_by: model.owned_by,
            })
            .collect())
    }
}

impl ModelListingProvider for AzureAiAdapter {
    fn list_models<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
    ) -> BoxFuture<'a, Result<Vec<ListedModel>, UpstreamError>> {
        Box::pin(self.list(d, c))
    }
}
