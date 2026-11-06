//! Azure OpenAI addressing and credentials: the deployment URL with its `api-version`, the
//! client's `api-version` whitelist (design A.3.13.4) and the Azure AD token (via
//! `infra-cloud-auth`).

use std::collections::BTreeSet;

use http::HeaderName;
use http::header::AUTHORIZATION;
use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_cloud_auth::CloudAuthError;
use litellm_infra_cloud_auth::azure::AzureAuth;
use litellm_ports::provider::{
    DeploymentView, ResolvedCredentials, UpstreamError, upstream_model_of,
};
use litellm_util::secret::SecretValue;
use url::Url;

pub const DEFAULT_API_VERSION: &str = "2025-02-01-preview";
pub const DEFAULT_RESPONSES_API_VERSION: &str = "preview";
pub const COGNITIVE_SERVICES_SCOPE: &str = "https://cognitiveservices.azure.com/.default";
const AD_HOST_SUFFIXES: [&str; 3] = [
    ".openai.azure.com",
    ".cognitiveservices.azure.com",
    ".services.ai.azure.com",
];
const API_VERSION_PARAM: &str = "api-version";
const VERSION_KEY: &str = "api_version";
const RESPONSES_VERSION_KEY: &str = "responses_api_version";

/// What a URL addresses: a model deployment (chat, completions, embeddings) or the resource
/// itself (Responses, model listing).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    Deployment,
    Responses,
    Resource,
}

/// The client asked for an `api-version` the deployment does not list.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("api-version `{0}` is not allowed on this deployment")]
pub struct ApiVersionRefused(pub String);

/// The version a call uses: the deployment's own, or the client's when the deployment lists it
/// in `client_api_versions`.
pub fn resolve_api_version(
    deployment: &str,
    requested: Option<&str>,
    allowed: &BTreeSet<String>,
) -> Result<String, ApiVersionRefused> {
    match requested {
        None => Ok(deployment.to_owned()),
        Some(version) if allowed.contains(version) => Ok(version.to_owned()),
        Some(version) => Err(ApiVersionRefused(version.to_owned())),
    }
}

fn refused(class: UpstreamErrorClass) -> UpstreamError {
    UpstreamError {
        class,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    }
}

fn valid_deployment_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

/// The base URL the compat adapter appends the protocol path to: the resource endpoint with the
/// deployment or `/openai` route and the `api-version` query.
pub(crate) fn base_url(
    d: &DeploymentView<'_>,
    target: Target,
    credentials: &ResolvedCredentials,
) -> Result<Url, UpstreamError> {
    if matches!(credentials, ResolvedCredentials::AzureAd(_)) && !ad_host_allowed(d.base_url) {
        tracing::error!(deployment = %d.row.id, "azure_ad_token_host_refused");
        return Err(refused(UpstreamErrorClass::Server));
    }
    let params = &d.row.params;
    let configured = |key: &str| d.provider_params.get(key).map(String::as_str);
    let default = match target {
        Target::Responses => configured(RESPONSES_VERSION_KEY)
            .or_else(|| configured(VERSION_KEY).filter(|version| !is_dated_ga(version)))
            .unwrap_or(DEFAULT_RESPONSES_API_VERSION),
        Target::Deployment | Target::Resource => {
            configured(VERSION_KEY).unwrap_or(DEFAULT_API_VERSION)
        }
    };
    let version = resolve_api_version(default, None, &params.client_api_versions)
        .map_err(|_| refused(UpstreamErrorClass::BadRequest))?;
    let root = d.base_url.path().trim_end_matches('/').to_owned();
    let path = match target {
        Target::Deployment => {
            let model = upstream_model_of(d.row, d.captured_model);
            if !valid_deployment_name(&model) {
                tracing::error!(deployment = %d.row.id, "azure_deployment_name_invalid");
                return Err(refused(UpstreamErrorClass::Server));
            }
            format!("{root}/openai/deployments/{model}")
        }
        Target::Responses => format!("{root}/openai/v1"),
        Target::Resource => format!("{root}/openai"),
    };
    let mut url = d.base_url.clone();
    url.set_path(&path);
    url.set_query(None);
    url.query_pairs_mut()
        .append_pair(API_VERSION_PARAM, &version);
    Ok(url)
}

/// The Azure AD token as the `Authorization` header the adapter sends.
pub fn bearer(token: &SecretValue) -> ResolvedCredentials {
    ResolvedCredentials::Header {
        name: HeaderName::from(AUTHORIZATION),
        value: SecretValue::new(format!("Bearer {}", token.expose())),
    }
}

/// The Azure AD credentials of a call: a token from `auth` for the Cognitive Services scope.
pub async fn ad_credentials(auth: &AzureAuth) -> Result<ResolvedCredentials, CloudAuthError> {
    auth.token(COGNITIVE_SERVICES_SCOPE)
        .await
        .map(ResolvedCredentials::AzureAd)
}

/// Whether a gateway-issued Azure AD token may be sent to `url`: an Azure OpenAI resource host
/// over https, never an arbitrary host a deployment names.
pub fn ad_host_allowed(url: &Url) -> bool {
    url.scheme() == "https"
        && url.host_str().is_some_and(|host| {
            let host = host.to_ascii_lowercase();
            AD_HOST_SUFFIXES.iter().any(|suffix| host.ends_with(suffix))
        })
}

/// A dated GA version (`2024-10-21`) predates the Responses API on Azure, so a deployment pinned
/// to one for chat uses the default Responses version unless it names its own.
fn is_dated_ga(version: &str) -> bool {
    let bytes = version.as_bytes();
    bytes.len() == 10
        && bytes.iter().enumerate().all(|(i, b)| {
            if matches!(i, 4 | 7) {
                *b == b'-'
            } else {
                b.is_ascii_digit()
            }
        })
}
