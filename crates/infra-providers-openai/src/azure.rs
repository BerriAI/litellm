//! Azure OpenAI addressing and credentials: the deployment URL with its `api-version`, the
//! client's `api-version` whitelist (design A.3.13.4) and the Azure AD token (via
//! `infra-cloud-auth`).

use std::collections::BTreeSet;

use http::header::AUTHORIZATION;
use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_cloud_auth::CloudAuthError;
use litellm_infra_cloud_auth::azure::AzureAuth;
pub use litellm_infra_providers_core::azure_hosts::{COGNITIVE_SERVICES_SCOPE, ad_host_allowed};
use litellm_ports::provider::{
    DeploymentView, ResolvedCredentials, UpstreamError, upstream_model_of,
};
use litellm_util::secret::SecretValue;
use url::Url;

pub const DEFAULT_API_VERSION: &str = "2025-02-01-preview";
pub const DEFAULT_RESPONSES_API_VERSION: &str = "preview";
const API_VERSION_PARAM: &str = "api-version";
const VERSION_KEY: &str = "api_version";
const RESPONSES_VERSION_KEY: &str = "responses_api_version";
const MAX_LOGGED_VERSION_CHARS: usize = 64;

/// What a URL addresses: a model deployment (chat, completions, embeddings) or the resource
/// itself (Responses, model listing).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    Deployment,
    Responses,
    Resource,
}

/// The version a call uses, and the client's value when the deployment does not list it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiVersion {
    pub used: String,
    pub ignored: Option<String>,
}

/// The version a call uses: the deployment's own, or the client's when the deployment lists it
/// in `client_api_versions`. A client value outside that list is not an error: the deployment's
/// version is used and the client's value is kept for the trace.
pub fn resolve_api_version(
    deployment: &str,
    requested: Option<&str>,
    allowed: &BTreeSet<String>,
) -> ApiVersion {
    match requested {
        Some(version) if allowed.contains(version) => ApiVersion {
            used: version.to_owned(),
            ignored: None,
        },
        _ => ApiVersion {
            used: deployment.to_owned(),
            ignored: requested.map(str::to_owned),
        },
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
    client_version: Option<&str>,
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
    let ApiVersion {
        used: version,
        ignored,
    } = resolve_api_version(default, client_version, &params.client_api_versions);
    if let Some(requested) = ignored {
        tracing::info!(
            deployment = %d.row.id,
            requested = ?requested.chars().take(MAX_LOGGED_VERSION_CHARS).collect::<String>(),
            "azure_client_api_version_ignored"
        );
    }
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
        name: AUTHORIZATION,
        value: SecretValue::new(format!("Bearer {}", token.expose())),
    }
}

/// The Azure AD credentials of a call: a token from `auth` for the Cognitive Services scope.
pub async fn ad_credentials(auth: &AzureAuth) -> Result<ResolvedCredentials, CloudAuthError> {
    auth.token(COGNITIVE_SERVICES_SCOPE)
        .await
        .map(ResolvedCredentials::AzureAd)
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
