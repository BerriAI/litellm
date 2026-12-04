//! Downstream client registration (RFC 7591) and client id metadata documents (design §8.10.12
//! "下游 client 注册"). Registration always yields a public client; a client id that is an https
//! URL names a metadata document the gateway fetches through the outbound URL policy and trusts
//! for a day, under the same redirect URI rules as a registration.

use std::sync::Arc;

use litellm_domain::ids::OAuthClientId;
use litellm_domain::oauth::client::{
    RegisteredClient, RegistrationInvalid, RegistrationRequest, cimd_client_id_valid,
    validate_registration,
};
use litellm_ports::clock::IdGen;
use litellm_ports::media::{DocumentFetcher, FetchScope};
use litellm_ports::oauth::OAuthClientRepo;
use litellm_ports::sessions::{FlowKind, FlowStore};
use serde::{Deserialize, Serialize};
use ulid::Ulid;
use url::Url;

use super::{OAuthConfig, OAuthError, OAuthErrorKind, sha256};

/// A metadata document larger than this is refused.
const MAX_CIMD_BYTES: u64 = 64 * 1024;
const CIMD_CACHE_PREFIX: &str = "cimd:";

/// A client as the authorization endpoints see it. `wire_id` is the `client_id` the client
/// presents (a ULID for a registered client, the document URL for a metadata document client);
/// `id` is the stored identity grants refer to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClientRecord {
    pub wire_id: String,
    pub id: OAuthClientId,
    pub redirect_uris: Vec<String>,
    pub name: Option<String>,
}

impl ClientRecord {
    fn registered(client: RegisteredClient, wire_id: String) -> ClientRecord {
        ClientRecord {
            wire_id,
            id: client.client_id,
            redirect_uris: client.redirect_uris,
            name: client.client_name,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct CimdDocument {
    client_id: String,
    client_name: Option<String>,
    #[serde(default)]
    redirect_uris: Vec<String>,
    #[serde(default)]
    token_endpoint_auth_method: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct CachedClient {
    name: Option<String>,
    redirect_uris: Vec<String>,
}

/// The stored identity of a metadata document client: the first 128 bits of the URL's SHA-256, so
/// one document is one client on every instance.
pub fn cimd_client_id(url: &Url) -> OAuthClientId {
    let digest = sha256(url.as_str());
    let mut head = [0_u8; 16];
    for (slot, byte) in head.iter_mut().zip(digest.iter()) {
        *slot = *byte;
    }
    OAuthClientId::new(Ulid::from_bytes(head))
}

fn rejected(error: RegistrationInvalid) -> OAuthError {
    match error {
        RegistrationInvalid::BadText(_) => OAuthError::new(
            OAuthErrorKind::InvalidClientMetadata,
            "a client metadata field is too long or holds control characters",
        ),
        RegistrationInvalid::NoRedirectUri
        | RegistrationInvalid::TooManyRedirectUris
        | RegistrationInvalid::RedirectUriTooLong
        | RegistrationInvalid::RedirectShape(_)
        | RegistrationInvalid::UntrustedRedirectUri
        | RegistrationInvalid::DuplicateRedirectUri => OAuthError::new(
            OAuthErrorKind::InvalidRedirectUri,
            "the redirect uris are not acceptable",
        ),
    }
}

pub struct RegistrationService<R, F> {
    clients: R,
    flows: F,
    fetcher: Arc<dyn DocumentFetcher>,
    ids: Arc<dyn IdGen>,
    cfg: Arc<OAuthConfig>,
}

impl<R: OAuthClientRepo, F: FlowStore> RegistrationService<R, F> {
    pub fn new(
        clients: R,
        flows: F,
        fetcher: Arc<dyn DocumentFetcher>,
        ids: Arc<dyn IdGen>,
        cfg: Arc<OAuthConfig>,
    ) -> RegistrationService<R, F> {
        RegistrationService {
            clients,
            flows,
            fetcher,
            ids,
            cfg,
        }
    }

    /// Registers a public client. The redirect URIs follow the rules of `domain::oauth::redirect`.
    pub async fn register(&self, req: RegistrationRequest) -> Result<RegisteredClient, OAuthError> {
        let id = OAuthClientId::new(self.ids.ulid());
        let client = validate_registration(id, req, &self.cfg.redirect).map_err(rejected)?;
        self.clients.create(&client).await.map_err(|error| {
            tracing::error!(%error, "oauth_client_registration_failed");
            OAuthError::unavailable()
        })?;
        tracing::info!(event = "oauth_client_registered", client = %client.client_id);
        Ok(client)
    }

    /// The client a request names. An unknown client, an unusable client id and a metadata
    /// document that cannot be fetched or does not validate are all `invalid_client`.
    pub async fn resolve_client(&self, client_id: &str) -> Result<ClientRecord, OAuthError> {
        if client_id.starts_with("https://") {
            return self.resolve_document(client_id).await;
        }
        let id: OAuthClientId = client_id
            .parse()
            .map_err(|_| OAuthError::invalid_client("unknown client"))?;
        let client = self
            .clients
            .get(id)
            .await
            .map_err(|error| {
                tracing::error!(%error, "oauth_client_lookup_failed");
                OAuthError::unavailable()
            })?
            .ok_or_else(|| OAuthError::invalid_client("unknown client"))?;
        Ok(ClientRecord::registered(client, id.to_string()))
    }

    async fn resolve_document(&self, raw: &str) -> Result<ClientRecord, OAuthError> {
        let url = Url::parse(raw)
            .ok()
            .filter(cimd_client_id_valid)
            .ok_or_else(|| OAuthError::invalid_client("unknown client"))?;
        let id = cimd_client_id(&url);
        let cache_key = format!("{CIMD_CACHE_PREFIX}{}", hex::encode(sha256(url.as_str())));
        let cached = self
            .flows
            .peek(FlowKind::McpCache, &cache_key)
            .await
            .map_err(|_| OAuthError::unavailable())?;
        if let Some(bytes) = cached
            && let Ok(hit) = serde_json::from_slice::<CachedClient>(&bytes)
        {
            return Ok(ClientRecord {
                wire_id: raw.to_owned(),
                id,
                redirect_uris: hit.redirect_uris,
                name: hit.name,
            });
        }
        let fetched = self
            .fetcher
            .fetch(FetchScope::Anonymous, &url, MAX_CIMD_BYTES)
            .await
            .map_err(|_| {
                OAuthError::invalid_client("the client metadata document is not available")
            })?;
        let document: CimdDocument = serde_json::from_slice(&fetched.data)
            .map_err(|_| OAuthError::invalid_client("the client metadata document is malformed"))?;
        if document.client_id != raw
            || document
                .token_endpoint_auth_method
                .as_deref()
                .is_some_and(|method| method != "none")
        {
            return Err(OAuthError::invalid_client(
                "the client metadata document does not describe a public client of this id",
            ));
        }
        let client = validate_registration(
            id,
            RegistrationRequest {
                redirect_uris: document.redirect_uris,
                client_name: document.client_name,
                software_id: None,
            },
            &self.cfg.redirect,
        )
        .map_err(|_| {
            OAuthError::invalid_client("the client metadata document is not acceptable")
        })?;
        self.clients.upsert(&client).await.map_err(|error| {
            tracing::error!(%error, "oauth_client_document_store_failed");
            OAuthError::unavailable()
        })?;
        let cache = CachedClient {
            name: client.client_name.clone(),
            redirect_uris: client.redirect_uris.clone(),
        };
        let bytes = serde_json::to_vec(&cache).map_err(|_| OAuthError::server_error())?;
        self.flows
            .put(FlowKind::McpCache, &cache_key, &bytes, self.cfg.cimd_ttl)
            .await
            .map_err(|_| OAuthError::unavailable())?;
        Ok(ClientRecord::registered(client, raw.to_owned()))
    }

    pub async fn touch(&self, client: &ClientRecord, now: jiff::Timestamp) {
        if let Err(error) = self.clients.touch_used(client.id, now).await {
            tracing::warn!(%error, "oauth_client_touch_failed");
        }
    }
}

/// What the authorization endpoints need of client resolution; [`RegistrationService`] is the
/// implementation, a test may stand another in.
pub trait ClientResolver: Send + Sync {
    fn resolve(
        &self,
        client_id: &str,
    ) -> impl std::future::Future<Output = Result<ClientRecord, OAuthError>> + Send;
}

impl<R: OAuthClientRepo, F: FlowStore> ClientResolver for RegistrationService<R, F> {
    fn resolve(
        &self,
        client_id: &str,
    ) -> impl std::future::Future<Output = Result<ClientRecord, OAuthError>> + Send {
        self.resolve_client(client_id)
    }
}
