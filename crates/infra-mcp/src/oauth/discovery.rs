use std::future::Future;
use std::time::Duration;

use litellm_infra_http::PoolKey;
use litellm_ports::sessions::{FlowKind, FlowStore};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use url::Url;

use super::{OAuthHttp, OAuthHttpError, Purpose};

const METADATA_TTL: Duration = Duration::from_secs(300);
const NEGATIVE_TTL: Duration = Duration::from_secs(60);
const AS_WELL_KNOWN: &str = "/.well-known/oauth-authorization-server";
const OIDC_WELL_KNOWN: &str = "/.well-known/openid-configuration";
const RESOURCE_WELL_KNOWN: &str = "/.well-known/oauth-protected-resource";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
#[serde(rename_all = "snake_case")]
pub enum DiscoveryError {
    #[error("no metadata document found")]
    NotFound,
    #[error("the metadata names another issuer or resource than the one requested")]
    IssuerMismatch,
    #[error("the metadata document is invalid")]
    Invalid,
    #[error("destination refused by the egress policy")]
    Blocked,
    #[error("metadata endpoint unavailable")]
    Unavailable,
    #[error("the endpoint does not corroborate the configured authorization url")]
    NotCorroborated,
    #[error("discovery cache unavailable")]
    CacheUnavailable,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsMetadata {
    pub issuer: String,
    pub token_endpoint: Url,
    pub authorization_endpoint: Option<Url>,
    pub registration_endpoint: Option<Url>,
    pub jwks_uri: Option<Url>,
    pub token_endpoint_auth_methods_supported: Vec<String>,
    pub code_challenge_methods_supported: Vec<String>,
}

/// What a discovered endpoint must agree with before it is used: the origin of the
/// administrator's `authorization_url` or one of `allowed_origins` (canonical
/// `scheme://host:port`), so a hostile metadata document cannot redirect credentials.
#[derive(Debug, Clone, Copy)]
pub struct Corroboration<'a> {
    pub authorization_url: &'a Url,
    pub allowed_origins: &'a [String],
}

impl Corroboration<'_> {
    fn accepts(&self, endpoint: &Url) -> bool {
        let Some(origin) = PoolKey::origin_of(endpoint) else {
            return false;
        };
        PoolKey::origin_of(self.authorization_url).as_deref() == Some(origin.as_str())
            || self.allowed_origins.contains(&origin)
    }
}

#[derive(Deserialize)]
struct RawMetadata {
    issuer: String,
    token_endpoint: String,
    authorization_endpoint: Option<String>,
    registration_endpoint: Option<String>,
    jwks_uri: Option<String>,
    token_endpoint_auth_methods_supported: Option<Vec<String>>,
    code_challenge_methods_supported: Option<Vec<String>>,
}

#[derive(Deserialize)]
struct RawResource {
    resource: String,
    authorization_servers: Vec<String>,
}

#[derive(Serialize, Deserialize)]
enum Entry<T> {
    Found(T),
    Failed(DiscoveryError),
}

/// RFC 8414 metadata of `issuer`. The document's `issuer` must equal the requested one, and
/// `token_endpoint` and `registration_endpoint` are only returned when they corroborate. The
/// document is cached for 300 s and a failure for 60 s, both before the corroboration check, so
/// a cached document never vouches for a different configured server.
pub async fn discover<C: FlowStore>(
    http: &OAuthHttp,
    cache: &C,
    issuer: &Url,
    corroboration: Corroboration<'_>,
) -> Result<AsMetadata, DiscoveryError> {
    let metadata = cached(cache, &format!("as:{issuer}"), fetch_metadata(http, issuer)).await?;
    let corroborated = corroboration.accepts(&metadata.token_endpoint)
        && metadata
            .registration_endpoint
            .as_ref()
            .is_none_or(|endpoint| corroboration.accepts(endpoint));
    if corroborated {
        Ok(metadata)
    } else {
        Err(DiscoveryError::NotCorroborated)
    }
}

/// RFC 9728 authorization servers of a protected `resource`; the document's `resource` must
/// equal the one requested.
pub async fn protected_resource_servers<C: FlowStore>(
    http: &OAuthHttp,
    cache: &C,
    resource: &Url,
) -> Result<Vec<Url>, DiscoveryError> {
    cached(
        cache,
        &format!("pr:{resource}"),
        fetch_resource(http, resource),
    )
    .await
}

async fn cached<C: FlowStore, T: Serialize + DeserializeOwned>(
    cache: &C,
    id: &str,
    fetch: impl Future<Output = Result<T, DiscoveryError>>,
) -> Result<T, DiscoveryError> {
    let hit = cache
        .peek(FlowKind::McpCache, id)
        .await
        .map_err(|_| DiscoveryError::CacheUnavailable)?;
    if let Some(entry) = hit.and_then(|bytes| serde_json::from_slice::<Entry<T>>(&bytes).ok()) {
        return match entry {
            Entry::Found(value) => Ok(value),
            Entry::Failed(error) => Err(error),
        };
    }
    let (entry, ttl, result) = match fetch.await {
        Ok(value) => {
            let bytes =
                serde_json::to_vec(&Entry::Found(&value)).map_err(|_| DiscoveryError::Invalid)?;
            (bytes, METADATA_TTL, Ok(value))
        }
        Err(error) => {
            let bytes = serde_json::to_vec(&Entry::<T>::Failed(error))
                .map_err(|_| DiscoveryError::Invalid)?;
            (bytes, NEGATIVE_TTL, Err(error))
        }
    };
    cache
        .put(FlowKind::McpCache, id, &entry, ttl)
        .await
        .map_err(|_| DiscoveryError::CacheUnavailable)?;
    result
}

async fn fetch_metadata(http: &OAuthHttp, issuer: &Url) -> Result<AsMetadata, DiscoveryError> {
    let body = first_document(http, &metadata_urls(issuer)).await?;
    let raw: RawMetadata = serde_json::from_value(body).map_err(|_| DiscoveryError::Invalid)?;
    if !same_identifier(&raw.issuer, issuer.as_str()) {
        return Err(DiscoveryError::IssuerMismatch);
    }
    Ok(AsMetadata {
        issuer: raw.issuer,
        token_endpoint: endpoint(&raw.token_endpoint)?,
        authorization_endpoint: raw
            .authorization_endpoint
            .as_deref()
            .map(endpoint)
            .transpose()?,
        registration_endpoint: raw
            .registration_endpoint
            .as_deref()
            .map(endpoint)
            .transpose()?,
        jwks_uri: raw.jwks_uri.as_deref().map(endpoint).transpose()?,
        token_endpoint_auth_methods_supported: raw
            .token_endpoint_auth_methods_supported
            .unwrap_or_default(),
        code_challenge_methods_supported: raw.code_challenge_methods_supported.unwrap_or_default(),
    })
}

async fn fetch_resource(http: &OAuthHttp, resource: &Url) -> Result<Vec<Url>, DiscoveryError> {
    let body = first_document(http, &[well_known(resource, RESOURCE_WELL_KNOWN)]).await?;
    let raw: RawResource = serde_json::from_value(body).map_err(|_| DiscoveryError::Invalid)?;
    if !same_identifier(&raw.resource, resource.as_str()) {
        return Err(DiscoveryError::IssuerMismatch);
    }
    let servers = raw
        .authorization_servers
        .iter()
        .map(|server| endpoint(server))
        .collect::<Result<Vec<_>, _>>()?;
    if servers.is_empty() {
        return Err(DiscoveryError::Invalid);
    }
    Ok(servers)
}

async fn first_document(
    http: &OAuthHttp,
    urls: &[Url],
) -> Result<serde_json::Value, DiscoveryError> {
    let mut transient = false;
    for url in urls {
        match http.get(Purpose::Discovery, url).await {
            Ok(response) if response.status.is_success() => {
                return response.json().ok_or(DiscoveryError::Invalid);
            }
            Ok(_) => {}
            Err(OAuthHttpError::Blocked) => return Err(DiscoveryError::Blocked),
            Err(_) => transient = true,
        }
    }
    Err(if transient {
        DiscoveryError::Unavailable
    } else {
        DiscoveryError::NotFound
    })
}

fn metadata_urls(issuer: &Url) -> Vec<Url> {
    let mut urls = vec![
        well_known(issuer, AS_WELL_KNOWN),
        well_known(issuer, OIDC_WELL_KNOWN),
    ];
    let mut appended = issuer.clone();
    appended.set_query(None);
    appended.set_fragment(None);
    let path = format!("{}{OIDC_WELL_KNOWN}", appended.path().trim_end_matches('/'));
    appended.set_path(&path);
    if !urls.contains(&appended) {
        urls.push(appended);
    }
    urls
}

fn well_known(base: &Url, suffix: &str) -> Url {
    let mut url = base.clone();
    let path = format!("{suffix}{}", base.path().trim_end_matches('/'));
    url.set_path(&path);
    url.set_query(None);
    url.set_fragment(None);
    url
}

fn same_identifier(document: &str, requested: &str) -> bool {
    document.trim_end_matches('/') == requested.trim_end_matches('/')
}

fn endpoint(text: &str) -> Result<Url, DiscoveryError> {
    let url = Url::parse(text).map_err(|_| DiscoveryError::Invalid)?;
    let plain = matches!(url.scheme(), "http" | "https")
        && url.host().is_some()
        && url.username().is_empty()
        && url.password().is_none()
        && url.fragment().is_none();
    if plain {
        Ok(url)
    } else {
        Err(DiscoveryError::Invalid)
    }
}
