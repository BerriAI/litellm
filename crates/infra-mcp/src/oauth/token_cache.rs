use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::ids::OrgId;
use litellm_ports::clock::Clock;
use litellm_ports::mcp::{LockHolder, TokenLock};
use litellm_ports::secrets::{OrgRowSealer, UserSealed};
use litellm_ports::sessions::{FlowKind, FlowStore};
use litellm_ports::telemetry::{McpMetrics, NoopMcpMetrics};
use litellm_util::secret::SecretValue;
use moka::Expiry;
use moka::future::Cache;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use zeroize::Zeroizing;

use super::AccessToken;
use super::client_credentials::{is_header_safe, lifetime_of};

const AAD_DOMAIN: &[u8] = b"litellm-mcp-token-cache-v1\0";

#[derive(Debug, Clone, Copy)]
pub struct TokenConfig {
    pub refresh_lead: Duration,
    pub min_ttl: Duration,
    pub default_ttl: Duration,
    pub lock_ttl: Duration,
    pub lock_poll: Duration,
    pub capacity: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CacheFault {
    Busy,
    StoreUnavailable,
    Sealing,
}

/// Where a token lives. `local` addresses the in-process entry and names the refresh lock,
/// `flow` the sealed copy shared between instances (organization servers only), and `fingerprint`
/// what the token was minted from: an entry minted from other inputs is never served.
pub(super) struct Slot {
    pub local: [u8; 32],
    pub flow: String,
    pub fingerprint: [u8; 32],
    pub owner: Option<OrgId>,
}

#[derive(Clone)]
pub(super) struct Cached {
    token: AccessToken,
    usable_until: Timestamp,
    fingerprint: [u8; 32],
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

#[derive(Serialize)]
struct SealedPlain<'a> {
    token: &'a str,
    expires_at: i64,
    usable_until: i64,
    scope: Option<&'a str>,
    fingerprint: String,
}

#[derive(Deserialize)]
struct OpenedPlain {
    token: String,
    expires_at: i64,
    usable_until: i64,
    scope: Option<String>,
    fingerprint: String,
}

pub(super) fn parse_token(
    cfg: &TokenConfig,
    now: Timestamp,
    slot: &Slot,
    body: &Value,
) -> Option<Cached> {
    let object = body.as_object()?;
    let value = object
        .get("access_token")
        .and_then(Value::as_str)
        .filter(|token| is_header_safe(token))?;
    let bearer = object
        .get("token_type")
        .and_then(Value::as_str)
        .is_some_and(|kind| kind.eq_ignore_ascii_case("bearer"));
    if !bearer {
        return None;
    }
    let ttl = match object.get("expires_in") {
        None => cfg.default_ttl,
        Some(raw) => lifetime_of(raw)?,
    };
    let expires_at = now.checked_add(ttl).ok()?;
    let usable = ttl
        .saturating_sub(cfg.refresh_lead)
        .max(cfg.min_ttl)
        .min(ttl);
    let usable_until = now.checked_add(usable).ok()?;
    Some(Cached {
        token: AccessToken {
            value: SecretValue::new(value),
            expires_at,
            scope: object
                .get("scope")
                .and_then(Value::as_str)
                .map(str::to_owned),
        },
        usable_until,
        fingerprint: slot.fingerprint,
    })
}

/// Access tokens of upstream OAuth servers. A token is kept in this process until shortly before
/// it expires. Tokens of organization servers are also shared between instances in `FlowStore`,
/// sealed under the organization key. Tokens of global servers never leave the process. Refreshes
/// take a `TokenLock`, so that of all instances only one calls the token endpoint at a time.
pub(super) struct SharedTokens<F, S, L> {
    flows: F,
    sealer: S,
    lock: L,
    clock: Arc<dyn Clock>,
    cfg: TokenConfig,
    wait: Duration,
    local: Cache<[u8; 32], Cached>,
    metrics: Arc<dyn McpMetrics>,
}

impl<F: FlowStore, S: OrgRowSealer, L: TokenLock> SharedTokens<F, S, L> {
    pub(super) fn new(
        flows: F,
        sealer: S,
        lock: L,
        clock: Arc<dyn Clock>,
        cfg: TokenConfig,
        wait: Duration,
    ) -> SharedTokens<F, S, L> {
        let local = Cache::builder()
            .max_capacity(cfg.capacity)
            .expire_after(Lifetime(Arc::clone(&clock)))
            .build();
        SharedTokens {
            flows,
            sealer,
            lock,
            clock,
            cfg,
            wait,
            local,
            metrics: Arc::new(NoopMcpMetrics),
        }
    }

    pub(super) fn with_metrics(mut self, metrics: Arc<dyn McpMetrics>) -> Self {
        self.metrics = metrics;
        self
    }

    pub(super) fn config(&self) -> &TokenConfig {
        &self.cfg
    }

    pub(super) async fn get<E, Fut>(
        &self,
        slot: &Slot,
        fetch: impl Fn() -> Fut,
    ) -> Result<AccessToken, E>
    where
        E: From<CacheFault> + Clone + Send + Sync + 'static,
        Fut: Future<Output = Result<Cached, E>>,
    {
        for _ in 0..2 {
            if let Some(hit) = self.local.get(&slot.local).await {
                if hit.usable_until > self.clock.now() && hit.fingerprint == slot.fingerprint {
                    return Ok(hit.token);
                }
                self.local.invalidate(&slot.local).await;
            }
            let cached = self
                .local
                .try_get_with(slot.local, self.refresh(slot, &fetch))
                .await
                .map_err(|error| (*error).clone())?;
            if cached.fingerprint == slot.fingerprint {
                return Ok(cached.token);
            }
            self.local.invalidate(&slot.local).await;
        }
        Err(CacheFault::Busy.into())
    }

    pub(super) async fn forget(&self, local: &[u8; 32], flow: &str) -> Result<(), CacheFault> {
        self.local.invalidate(local).await;
        self.flows
            .take(FlowKind::McpCache, flow)
            .await
            .map(drop)
            .map_err(|_| CacheFault::StoreUnavailable)
    }

    async fn refresh<E, Fut>(&self, slot: &Slot, fetch: &impl Fn() -> Fut) -> Result<Cached, E>
    where
        E: From<CacheFault>,
        Fut: Future<Output = Result<Cached, E>>,
    {
        let name = hex::encode(slot.local);
        let deadline = tokio::time::Instant::now() + self.wait;
        let holder = loop {
            if let Some(hit) = self.read_org(slot).await? {
                return Ok(hit);
            }
            match self.lock.try_acquire(&name, self.cfg.lock_ttl).await {
                Err(_) => return Err(CacheFault::StoreUnavailable.into()),
                Ok(Some(holder)) => break holder,
                Ok(None) if tokio::time::Instant::now() >= deadline => {
                    return Err(CacheFault::Busy.into());
                }
                Ok(None) => tokio::time::sleep(self.cfg.lock_poll).await,
            }
        };
        let outcome = self.fetch_and_store(slot, fetch).await;
        self.release(&name, &holder).await;
        outcome
    }

    async fn release(&self, name: &str, holder: &LockHolder) {
        if self.lock.release(name, holder).await.is_err() {
            tracing::warn!("token refresh lock could not be released, it expires on its own");
        }
    }

    async fn fetch_and_store<E, Fut>(
        &self,
        slot: &Slot,
        fetch: &impl Fn() -> Fut,
    ) -> Result<Cached, E>
    where
        E: From<CacheFault>,
        Fut: Future<Output = Result<Cached, E>>,
    {
        if let Some(hit) = self.read_org(slot).await? {
            return Ok(hit);
        }
        let cached = match fetch().await {
            Ok(cached) => cached,
            Err(error) => {
                self.metrics.oauth_refresh("failed");
                return Err(error);
            }
        };
        self.metrics.oauth_refresh("ok");
        self.write_org(slot, &cached).await?;
        Ok(cached)
    }

    async fn read_org(&self, slot: &Slot) -> Result<Option<Cached>, CacheFault> {
        let Some(org) = slot.owner else {
            return Ok(None);
        };
        let stored = self
            .flows
            .peek(FlowKind::McpCache, &slot.flow)
            .await
            .map_err(|_| CacheFault::StoreUnavailable)?;
        let Some(sealed) = stored.as_deref().and_then(decode_frame) else {
            return Ok(None);
        };
        let Ok(plain) = self.sealer.open(org, &aad(org, &slot.flow), &sealed).await else {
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
        if opened.fingerprint != hex::encode(slot.fingerprint) {
            return Ok(None);
        }
        Ok((usable_until > self.clock.now()).then(|| Cached {
            token: AccessToken {
                value: SecretValue::new(opened.token),
                expires_at,
                scope: opened.scope,
            },
            usable_until,
            fingerprint: slot.fingerprint,
        }))
    }

    async fn write_org(&self, slot: &Slot, cached: &Cached) -> Result<(), CacheFault> {
        let Some(org) = slot.owner else {
            return Ok(());
        };
        let plain = Zeroizing::new(
            serde_json::to_vec(&SealedPlain {
                token: cached.token.value.expose(),
                expires_at: cached.token.expires_at.as_millisecond(),
                usable_until: cached.usable_until.as_millisecond(),
                scope: cached.token.scope.as_deref(),
                fingerprint: hex::encode(cached.fingerprint),
            })
            .map_err(|_| CacheFault::Sealing)?,
        );
        let sealed = self
            .sealer
            .seal(org, &aad(org, &slot.flow), &plain)
            .await
            .map_err(|_| CacheFault::Sealing)?;
        let ttl = remaining(cached.usable_until, self.clock.now());
        self.flows
            .put(FlowKind::McpCache, &slot.flow, &encode_frame(&sealed), ttl)
            .await
            .map_err(|_| CacheFault::StoreUnavailable)
    }
}

fn aad(org: OrgId, flow: &str) -> Vec<u8> {
    let mut aad = AAD_DOMAIN.to_vec();
    aad.extend_from_slice(org.to_string().as_bytes());
    aad.push(0);
    aad.extend_from_slice(flow.as_bytes());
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

pub(super) fn digest(domain: &[u8], parts: &[&str]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(domain);
    for part in parts {
        hasher.update((part.len() as u64).to_be_bytes());
        hasher.update(part.as_bytes());
    }
    hasher.finalize().into()
}
