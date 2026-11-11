use std::sync::Arc;
use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::ids::OrgId;
use litellm_domain::mcp::auth::{ClientAuthMethod, UpstreamAuth};
use litellm_domain::mcp::server::McpServerDef;
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::mcp::{LockHolder, TokenLock};
use litellm_ports::secrets::{OrgRowSealer, UserSealed};
use litellm_ports::sessions::{FlowKind, FlowStore};
use litellm_util::secret::SecretValue;
use moka::Expiry;
use moka::future::Cache;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use url::Url;
use zeroize::Zeroizing;

use super::client_auth::{Assertion, ClientAuthError, ClientCreds, apply};
use super::{AccessToken, OAuthHttp, OAuthHttpError, OAuthResponse, Purpose, TokenForm};

const KEY_DOMAIN: &[u8] = b"litellm-mcp-client-credentials-token-v1\0";
const AAD_DOMAIN: &[u8] = b"litellm-mcp-token-cache-v1\0";
const MAX_ERROR_CODE: usize = 64;

#[derive(Debug, Clone, Copy)]
pub struct TokenConfig {
    pub refresh_lead: Duration,
    pub min_ttl: Duration,
    pub default_ttl: Duration,
    pub lock_ttl: Duration,
    pub lock_poll: Duration,
    pub capacity: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TokenError {
    #[error("the server does not authenticate with client credentials")]
    NotClientCredentials,
    #[error(transparent)]
    ClientAuth(#[from] ClientAuthError),
    #[error("the token endpoint refused the request")]
    Rejected { error: Option<String> },
    #[error("the token response is invalid")]
    InvalidResponse,
    #[error("destination refused by the egress policy")]
    Blocked,
    #[error("the token endpoint timed out")]
    Timeout,
    #[error("the token endpoint is unavailable")]
    Unavailable,
    #[error("another instance holds the refresh lock for too long")]
    Busy,
    #[error("the token lock or cache is unavailable")]
    StoreUnavailable,
    #[error("the organization key is unavailable")]
    Sealing,
}

#[derive(Clone)]
struct Cached {
    token: AccessToken,
    usable_until: Timestamp,
}

struct Lifetime(Arc<dyn Clock>);

impl Expiry<[u8; 32], Cached> for Lifetime {
    fn expire_after_create(
        &self,
        _key: &[u8; 32],
        value: &Cached,
        _created_at: std::time::Instant,
    ) -> Option<Duration> {
        Some(remaining(value.usable_until, self.0.now()))
    }
}

fn remaining(until: Timestamp, now: Timestamp) -> Duration {
    Duration::try_from(until.duration_since(now)).unwrap_or_default()
}

struct Params<'a> {
    token_url: &'a Url,
    scopes: &'a [String],
    audience: Option<&'a str>,
    resource: Option<&'a str>,
    method: ClientAuthMethod,
}

impl<'a> Params<'a> {
    fn of(server: &'a McpServerDef) -> Result<Params<'a>, TokenError> {
        match &server.auth {
            UpstreamAuth::Oauth2ClientCredentials {
                token_url,
                scopes,
                audience,
                resource,
                token_endpoint_auth,
            } => Ok(Params {
                token_url,
                scopes,
                audience: audience.as_deref(),
                resource: resource.as_deref(),
                method: *token_endpoint_auth,
            }),
            _ => Err(TokenError::NotClientCredentials),
        }
    }
}

#[derive(Serialize)]
struct SealedPlain<'a> {
    token: &'a str,
    expires_at: i64,
    usable_until: i64,
    scope: Option<&'a str>,
}

#[derive(Deserialize)]
struct OpenedPlain {
    token: String,
    expires_at: i64,
    usable_until: i64,
    scope: Option<String>,
}

/// `client_credentials` access tokens of upstream MCP servers. A token is kept in this process
/// until shortly before it expires. Tokens of organization servers are also shared between
/// instances in `FlowStore`, sealed under the organization key. Tokens of global servers never
/// leave the process. Refreshes take a `TokenLock`, so that of all instances only one calls the
/// token endpoint at a time.
pub struct TokenSource<F, S, L> {
    http: OAuthHttp,
    flows: F,
    sealer: S,
    lock: L,
    clock: Arc<dyn Clock>,
    ids: Arc<dyn IdGen>,
    cfg: TokenConfig,
    local: Cache<[u8; 32], Cached>,
}

impl<F: FlowStore, S: OrgRowSealer, L: TokenLock> TokenSource<F, S, L> {
    pub fn new(
        http: OAuthHttp,
        flows: F,
        sealer: S,
        lock: L,
        clock: Arc<dyn Clock>,
        ids: Arc<dyn IdGen>,
        cfg: TokenConfig,
    ) -> TokenSource<F, S, L> {
        let local = Cache::builder()
            .max_capacity(cfg.capacity)
            .expire_after(Lifetime(Arc::clone(&clock)))
            .build();
        TokenSource {
            http,
            flows,
            sealer,
            lock,
            clock,
            ids,
            cfg,
            local,
        }
    }

    pub async fn token(
        &self,
        server: &McpServerDef,
        creds: &ClientCreds,
    ) -> Result<AccessToken, TokenError> {
        let params = Params::of(server)?;
        let key = cache_key(server, &params, creds);
        if let Some(hit) = self.local.get(&key).await {
            if hit.usable_until > self.clock.now() {
                return Ok(hit.token);
            }
            self.local.invalidate(&key).await;
        }
        self.local
            .try_get_with(key, self.refresh(server, &params, creds, key))
            .await
            .map(|cached| cached.token)
            .map_err(|error| (*error).clone())
    }

    async fn refresh(
        &self,
        server: &McpServerDef,
        params: &Params<'_>,
        creds: &ClientCreds,
        key: [u8; 32],
    ) -> Result<Cached, TokenError> {
        let name = hex::encode(key);
        let deadline = tokio::time::Instant::now() + self.http.limits().timeout;
        let holder = loop {
            if let Some(org) = server.owner_org
                && let Some(hit) = self.read_org(org, &key).await?
            {
                return Ok(hit);
            }
            match self.lock.try_acquire(&name, self.cfg.lock_ttl).await {
                Err(_) => return Err(TokenError::StoreUnavailable),
                Ok(Some(holder)) => break holder,
                Ok(None) if tokio::time::Instant::now() >= deadline => {
                    return Err(TokenError::Busy);
                }
                Ok(None) => tokio::time::sleep(self.cfg.lock_poll).await,
            }
        };
        let outcome = self.fetch_and_store(server, params, creds, &key).await;
        self.release(&name, &holder).await;
        outcome
    }

    async fn release(&self, name: &str, holder: &LockHolder) {
        if self.lock.release(name, holder).await.is_err() {
            tracing::warn!("token refresh lock could not be released, it expires on its own");
        }
    }

    async fn fetch_and_store(
        &self,
        server: &McpServerDef,
        params: &Params<'_>,
        creds: &ClientCreds,
        key: &[u8; 32],
    ) -> Result<Cached, TokenError> {
        if let Some(org) = server.owner_org
            && let Some(hit) = self.read_org(org, key).await?
        {
            return Ok(hit);
        }
        let cached = self.request(params, creds).await?;
        if let Some(org) = server.owner_org {
            self.write_org(org, key, &cached).await?;
        }
        Ok(cached)
    }

    async fn request(
        &self,
        params: &Params<'_>,
        creds: &ClientCreds,
    ) -> Result<Cached, TokenError> {
        let mut form = TokenForm::new();
        form.push("grant_type", "client_credentials");
        if !params.scopes.is_empty() {
            form.push("scope", &params.scopes.join(" "));
        }
        if let Some(audience) = params.audience {
            form.push("audience", audience);
        }
        if let Some(resource) = params.resource {
            form.push("resource", resource);
        }
        let jti = self.ids.ulid().to_string();
        let assertion = Assertion {
            audience: params.token_url,
            now: self.clock.now(),
            jti: &jti,
        };
        let headers = apply(params.method, creds, &assertion, &mut form)?;
        let response = self
            .http
            .post_form(Purpose::Token, params.token_url, headers, &form)
            .await
            .map_err(token_error_of)?;
        let status = response.status;
        if status.is_success() {
            return self.parse(&response);
        }
        if status.as_u16() == 400 || status.as_u16() == 401 {
            return Err(TokenError::Rejected {
                error: error_code(&response),
            });
        }
        Err(if status.is_server_error() {
            TokenError::Unavailable
        } else {
            TokenError::InvalidResponse
        })
    }

    fn parse(&self, response: &OAuthResponse) -> Result<Cached, TokenError> {
        let body = response.json().ok_or(TokenError::InvalidResponse)?;
        let object = body.as_object().ok_or(TokenError::InvalidResponse)?;
        let value = object
            .get("access_token")
            .and_then(Value::as_str)
            .filter(|token| is_header_safe(token))
            .ok_or(TokenError::InvalidResponse)?;
        let bearer = object
            .get("token_type")
            .and_then(Value::as_str)
            .is_some_and(|kind| kind.eq_ignore_ascii_case("bearer"));
        if !bearer {
            return Err(TokenError::InvalidResponse);
        }
        let ttl = match object.get("expires_in") {
            None => self.cfg.default_ttl,
            Some(raw) => lifetime_of(raw).ok_or(TokenError::InvalidResponse)?,
        };
        let now = self.clock.now();
        let expires_at = now
            .checked_add(ttl)
            .map_err(|_| TokenError::InvalidResponse)?;
        let usable = ttl
            .saturating_sub(self.cfg.refresh_lead)
            .max(self.cfg.min_ttl)
            .min(ttl);
        let usable_until = now
            .checked_add(usable)
            .map_err(|_| TokenError::InvalidResponse)?;
        Ok(Cached {
            token: AccessToken {
                value: SecretValue::new(value),
                expires_at,
                scope: object
                    .get("scope")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
            },
            usable_until,
        })
    }

    async fn read_org(&self, org: OrgId, key: &[u8; 32]) -> Result<Option<Cached>, TokenError> {
        let stored = self
            .flows
            .peek(FlowKind::McpCache, &flow_id(key))
            .await
            .map_err(|_| TokenError::StoreUnavailable)?;
        let Some(sealed) = stored.as_deref().and_then(decode_frame) else {
            return Ok(None);
        };
        let Ok(plain) = self.sealer.open(org, &aad(org, key), &sealed).await else {
            tracing::warn!("cached upstream token cannot be opened, it is fetched again");
            return Ok(None);
        };
        let Ok(opened) = serde_json::from_slice::<OpenedPlain>(&plain) else {
            return Ok(None);
        };
        let (Ok(expires_at), Ok(usable_until)) = (
            Timestamp::from_millisecond(opened.expires_at),
            Timestamp::from_millisecond(opened.usable_until),
        ) else {
            return Ok(None);
        };
        Ok((usable_until > self.clock.now()).then(|| Cached {
            token: AccessToken {
                value: SecretValue::new(opened.token),
                expires_at,
                scope: opened.scope,
            },
            usable_until,
        }))
    }

    async fn write_org(
        &self,
        org: OrgId,
        key: &[u8; 32],
        cached: &Cached,
    ) -> Result<(), TokenError> {
        let plain = Zeroizing::new(
            serde_json::to_vec(&SealedPlain {
                token: cached.token.value.expose(),
                expires_at: cached.token.expires_at.as_millisecond(),
                usable_until: cached.usable_until.as_millisecond(),
                scope: cached.token.scope.as_deref(),
            })
            .map_err(|_| TokenError::Sealing)?,
        );
        let sealed = self
            .sealer
            .seal(org, &aad(org, key), &plain)
            .await
            .map_err(|_| TokenError::Sealing)?;
        let ttl = remaining(cached.usable_until, self.clock.now());
        self.flows
            .put(
                FlowKind::McpCache,
                &flow_id(key),
                &encode_frame(&sealed),
                ttl,
            )
            .await
            .map_err(|_| TokenError::StoreUnavailable)
    }
}

pub(super) fn token_error_of(error: OAuthHttpError) -> TokenError {
    match error {
        OAuthHttpError::Blocked => TokenError::Blocked,
        OAuthHttpError::Timeout => TokenError::Timeout,
        OAuthHttpError::TooLarge | OAuthHttpError::Unavailable => TokenError::Unavailable,
    }
}

pub(super) fn error_code(response: &OAuthResponse) -> Option<String> {
    response
        .json()?
        .get("error")?
        .as_str()
        .filter(|code| {
            code.len() <= MAX_ERROR_CODE
                && code
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        })
        .map(str::to_owned)
}

pub(super) fn lifetime_of(raw: &Value) -> Option<Duration> {
    let seconds = raw
        .as_u64()
        .or_else(|| raw.as_str().and_then(|text| text.parse().ok()))?;
    (seconds > 0).then(|| Duration::from_secs(seconds))
}

pub(super) fn is_header_safe(token: &str) -> bool {
    !token.is_empty() && token.bytes().all(|b| b.is_ascii_graphic())
}

fn cache_key(server: &McpServerDef, params: &Params<'_>, creds: &ClientCreds) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(KEY_DOMAIN);
    let owner = server
        .owner_org
        .map_or_else(|| "global".to_owned(), |org| format!("org:{org}"));
    let method = format!("{:?}", params.method);
    let scopes = params.scopes.join(" ");
    for part in [
        owner.as_str(),
        server.name.as_str(),
        params.token_url.as_str(),
        creds.client_id.as_str(),
        method.as_str(),
        scopes.as_str(),
        params.audience.unwrap_or_default(),
        params.resource.unwrap_or_default(),
    ] {
        hasher.update((part.len() as u64).to_be_bytes());
        hasher.update(part.as_bytes());
    }
    hasher.finalize().into()
}

fn flow_id(key: &[u8; 32]) -> String {
    format!("tok:{}", hex::encode(key))
}

fn aad(org: OrgId, key: &[u8; 32]) -> Vec<u8> {
    let mut aad = AAD_DOMAIN.to_vec();
    aad.extend_from_slice(org.to_string().as_bytes());
    aad.push(0);
    aad.extend_from_slice(key);
    aad
}

fn encode_frame(sealed: &UserSealed) -> Vec<u8> {
    let length = u32::try_from(sealed.ciphertext.len()).unwrap_or(u32::MAX);
    let mut frame = length.to_be_bytes().to_vec();
    frame.extend_from_slice(&sealed.ciphertext);
    frame.extend_from_slice(&sealed.dek_wrapped);
    frame
}

fn decode_frame(frame: &[u8]) -> Option<UserSealed> {
    let (length, rest) = frame.split_first_chunk::<4>()?;
    let length = usize::try_from(u32::from_be_bytes(*length)).ok()?;
    let (ciphertext, dek_wrapped) = rest.split_at_checked(length)?;
    Some(UserSealed {
        ciphertext: ciphertext.to_vec(),
        dek_wrapped: dek_wrapped.to_vec(),
    })
}
