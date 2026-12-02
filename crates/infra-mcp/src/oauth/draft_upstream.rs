//! The upstream half of the OAuth flow of a server draft (design §8.10.12, §8.10.15): discovery
//! from the server's own URL, RFC 7591 registration, the S256 authorization URL and the code
//! redemption. The draft's server is not saved, so nothing is stored here: the flow state parked
//! by [`AuthorizationCodeClient`] is single use, and the tokens go back to the caller.

use http::HeaderMap;
use jiff::Timestamp;
use litellm_domain::mcp::auth::{ClientAuthMethod, UpstreamAuth};
use litellm_domain::mcp::server::McpServerDef;
use litellm_ports::mcp::{TokenLock, UpstreamCredentialStore};
use litellm_ports::mcp_server_ops::{
    DraftGrant, DraftUpstream, FlowClient, FlowTarget, RelayFault, UpstreamClient,
    UpstreamRegistration,
};
use litellm_ports::oauth::IdTokenVerifier;
use litellm_ports::sessions::FlowStore;
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value, json};
use url::Url;

use super::authorization_code::{
    AuthorizationCodeClient, ExchangeError, GatewayUser, UpstreamOAuth,
};
use super::client_auth::ClientCreds;
use super::discovery::{Corroboration, DiscoveryError, discover, protected_resource_servers};
use super::{OAuthHttp, OAuthHttpError, Purpose};

/// The longest `error` and `error_description` of an upstream refusal that is passed on.
const MAX_FAULT_FIELD: usize = 256;

/// [`DraftUpstream`] over the outbound OAuth door and the authorization code client.
pub struct DraftRelayClient<F, V, S, L> {
    http: OAuthHttp,
    flows: F,
    code: AuthorizationCodeClient<F, V, S, L>,
}

impl<F, V, S, L> DraftRelayClient<F, V, S, L> {
    /// `flows` is the cache discovery documents are kept in; `code` parks the flow state in its
    /// own store handle.
    pub fn new(
        http: OAuthHttp,
        flows: F,
        code: AuthorizationCodeClient<F, V, S, L>,
    ) -> DraftRelayClient<F, V, S, L> {
        DraftRelayClient { http, flows, code }
    }
}

fn discovery_fault(error: DiscoveryError) -> RelayFault {
    match error {
        DiscoveryError::Blocked => RelayFault::Blocked,
        DiscoveryError::Unavailable | DiscoveryError::CacheUnavailable => RelayFault::Unavailable,
        DiscoveryError::NotFound
        | DiscoveryError::IssuerMismatch
        | DiscoveryError::Invalid
        | DiscoveryError::NotCorroborated => {
            RelayFault::UpstreamFault("the discovery documents are not usable".to_owned())
        }
    }
}

fn http_fault(error: OAuthHttpError) -> RelayFault {
    match error {
        OAuthHttpError::Blocked => RelayFault::Blocked,
        OAuthHttpError::Timeout | OAuthHttpError::TooLarge | OAuthHttpError::Unavailable => {
            RelayFault::Unavailable
        }
    }
}

fn exchange_fault(error: ExchangeError) -> RelayFault {
    match error {
        ExchangeError::NotAuthorizationCode => RelayFault::NotOAuth,
        ExchangeError::Discovery(error) => discovery_fault(error),
        ExchangeError::NoAuthorizationEndpoint => RelayFault::Unsupported("authorization endpoint"),
        ExchangeError::PkceUnsupported => RelayFault::Unsupported("S256 PKCE support"),
        ExchangeError::Blocked => RelayFault::Blocked,
        ExchangeError::Timeout
        | ExchangeError::Unavailable
        | ExchangeError::Busy
        | ExchangeError::StoreUnavailable => RelayFault::Unavailable,
        other => RelayFault::UpstreamFault(other.code().to_owned()),
    }
}

/// The definition a flow runs under. A server that authorizes with an authorization code runs as
/// it is; a server that delegates its authorization (or passes the caller's through) has no
/// identity binding or token rules of its own, so it runs as a bridged flow, which has none.
fn flow_def(def: &McpServerDef) -> Result<McpServerDef, RelayFault> {
    match &def.auth {
        UpstreamAuth::Oauth2AuthorizationCode { .. }
        | UpstreamAuth::OauthDelegate { dcr_bridge: true } => Ok(def.clone()),
        UpstreamAuth::OauthDelegate { dcr_bridge: false } | UpstreamAuth::TruePassthrough => {
            let mut bridged = def.clone();
            bridged.auth = UpstreamAuth::OauthDelegate { dcr_bridge: true };
            Ok(bridged)
        }
        _ => Err(RelayFault::NotOAuth),
    }
}

/// How the client authenticates at the token endpoint: by what it was registered with, and a
/// client that has a secret and names nothing is sent as `client_secret_basic`.
fn auth_method(client: &FlowClient<'_>) -> Result<ClientAuthMethod, RelayFault> {
    match (client.auth_method, client.secret) {
        (Some("none"), _) | (None, None) => Ok(ClientAuthMethod::None),
        (Some("client_secret_post"), Some(_)) => Ok(ClientAuthMethod::ClientSecretPost),
        (Some("client_secret_basic"), Some(_)) | (None, Some(_)) => {
            Ok(ClientAuthMethod::ClientSecretBasic)
        }
        _ => Err(RelayFault::Unsupported("supported client authentication")),
    }
}

fn bounded(value: Option<&Value>) -> Option<String> {
    value
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty() && text.len() <= MAX_FAULT_FIELD)
        .map(str::to_owned)
}

/// The fault of a refused registration (RFC 7591 §3.2.2). The upstream's HTTP status is not
/// consulted when the body carries an `error`: `server_error`, `temporarily_unavailable` and
/// `invalid_target` blame the upstream or the gateway's configuration, any other code is the
/// caller's to act on; a bare 401 or 403 is a refusal to register, anything else a protocol fault.
fn registration_fault(status: u16, body: Option<&Value>) -> RelayFault {
    let fields = body.and_then(Value::as_object);
    let code = fields.and_then(|fields| bounded(fields.get("error")));
    match code {
        Some(code) if matches!(code.as_str(), "server_error" | "temporarily_unavailable") => {
            RelayFault::UpstreamFault(code)
        }
        Some(code) if code == "invalid_target" => RelayFault::UpstreamFault(code),
        Some(code) => RelayFault::Rejected {
            description: fields.and_then(|fields| bounded(fields.get("error_description"))),
            code,
        },
        None if status == 401 || status == 403 => RelayFault::Refused(status),
        None => RelayFault::UpstreamFault(format!("registration failed with HTTP {status}")),
    }
}

fn registration_body(request: &UpstreamRegistration) -> Value {
    let mut body = Map::new();
    body.insert("client_name".to_owned(), json!(request.client_name));
    body.insert("redirect_uris".to_owned(), json!(request.redirect_uris));
    body.insert("grant_types".to_owned(), json!(request.grant_types));
    body.insert("response_types".to_owned(), json!(request.response_types));
    body.insert(
        "token_endpoint_auth_method".to_owned(),
        json!(request.token_endpoint_auth_method),
    );
    if let Some(application_type) = &request.application_type {
        body.insert("application_type".to_owned(), json!(application_type));
    }
    Value::Object(body)
}

/// The client of a successful registration reply; a reply without a usable `client_id` is a
/// protocol fault, whatever its status said.
fn registered(
    issuer: Url,
    token_endpoint: Url,
    reply: &Value,
) -> Result<UpstreamClient, RelayFault> {
    let unusable =
        || RelayFault::UpstreamFault("the registration reply has no client_id".to_owned());
    let fields = reply.as_object().ok_or_else(unusable)?;
    let client_id = fields
        .get("client_id")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
        .ok_or_else(unusable)?
        .to_owned();
    let secret = fields
        .get("client_secret")
        .and_then(Value::as_str)
        .filter(|secret| !secret.is_empty())
        .map(SecretValue::new);
    let secret_expires_at = fields
        .get("client_secret_expires_at")
        .and_then(Value::as_i64)
        .filter(|at| *at > 0)
        .and_then(|at| Timestamp::from_second(at).ok());
    let redirect_uris = fields
        .get("redirect_uris")
        .and_then(Value::as_array)
        .map(|uris| {
            uris.iter()
                .filter_map(|uri| uri.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default();
    Ok(UpstreamClient {
        issuer,
        token_endpoint,
        client_id,
        client_secret: secret,
        token_endpoint_auth_method: bounded(fields.get("token_endpoint_auth_method")),
        redirect_uris,
        secret_expires_at,
    })
}

impl<F, V, S, L> DraftRelayClient<F, V, S, L>
where
    F: FlowStore,
{
    async fn issuer_of(&self, def: &McpServerDef) -> Result<Url, RelayFault> {
        let resource = def.url.as_ref().ok_or(RelayFault::NotOAuth)?;
        flow_def(def)?;
        let servers = protected_resource_servers(&self.http, &self.flows, resource)
            .await
            .map_err(discovery_fault)?;
        servers
            .into_iter()
            .next()
            .ok_or_else(|| RelayFault::UpstreamFault("no authorization server".to_owned()))
    }
}

fn user_of(target: &FlowTarget<'_>) -> GatewayUser {
    GatewayUser {
        id: target.user,
        org: target.org,
        email: target.email.map(str::to_owned),
    }
}

impl<F, V, S, L> DraftUpstream for DraftRelayClient<F, V, S, L>
where
    F: FlowStore,
    V: IdTokenVerifier,
    S: UpstreamCredentialStore,
    L: TokenLock,
{
    async fn issuer(&self, def: &McpServerDef) -> Result<Url, RelayFault> {
        self.issuer_of(def).await
    }

    async fn register(
        &self,
        def: &McpServerDef,
        request: &UpstreamRegistration,
    ) -> Result<UpstreamClient, RelayFault> {
        let issuer = self.issuer_of(def).await?;
        let metadata = discover(
            &self.http,
            &self.flows,
            &issuer,
            Corroboration {
                authorization_url: &issuer,
                allowed_origins: &[],
            },
        )
        .await
        .map_err(discovery_fault)?;
        let token_endpoint = metadata.token_endpoint.clone();
        let endpoint = metadata
            .registration_endpoint
            .ok_or(RelayFault::NoRegistration)?;
        let response = self
            .http
            .post_json(
                Purpose::Registration,
                &endpoint,
                HeaderMap::new(),
                &registration_body(request),
            )
            .await
            .map_err(http_fault)?;
        if !response.status.is_success() {
            return Err(registration_fault(
                response.status.as_u16(),
                response.json().as_ref(),
            ));
        }
        let reply = response.json().ok_or_else(|| {
            RelayFault::UpstreamFault("the registration reply is not JSON".to_owned())
        })?;
        registered(issuer, token_endpoint, &reply)
    }

    async fn authorize(
        &self,
        target: &FlowTarget<'_>,
        client: &FlowClient<'_>,
        redirect: &Url,
        scopes: &[String],
    ) -> Result<Url, RelayFault> {
        let def = flow_def(target.def)?;
        let creds = ClientCreds::new(client.client_id.to_owned(), client.secret.cloned());
        let up = UpstreamOAuth {
            id: target.draft,
            server: &def,
            issuer: client.issuer,
            allowed_origins: &[],
            client: &creds,
            client_auth: auth_method(client)?,
            scopes,
        };
        self.code
            .start(&up, &user_of(target), redirect)
            .await
            .map_err(exchange_fault)
    }

    async fn redeem(
        &self,
        target: &FlowTarget<'_>,
        client: &FlowClient<'_>,
        code: &str,
        state: &str,
        issuer: Option<&str>,
    ) -> Result<DraftGrant, RelayFault> {
        let def = flow_def(target.def)?;
        let creds = ClientCreds::new(client.client_id.to_owned(), client.secret.cloned());
        let up = UpstreamOAuth {
            id: target.draft,
            server: &def,
            issuer: client.issuer,
            allowed_origins: &[],
            client: &creds,
            client_auth: auth_method(client)?,
            scopes: &[],
        };
        let grant = self
            .code
            .exchange_unstored(&up, &user_of(target), code, state, issuer)
            .await
            .map_err(exchange_fault)?;
        Ok(DraftGrant {
            access: grant.access_token,
            expires_at: grant.expires_at,
            scopes: grant.scopes,
        })
    }
}
