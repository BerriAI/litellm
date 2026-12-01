//! Device authorization (RFC 8628) for command line logins without a browser on the same machine
//! (design §8.10.12, §8.27.1).
//!
//! The device code is a long random secret only the polling client holds; the user code is a short
//! consonant string the person types on the verification page after logging in to the gateway.
//! Both records are sealed in `FlowStore`. Approval needs a login session and CSRF (checked by the
//! caller) and names the user and team the grant is for; the approved record is handed out once,
//! by an atomic take. A command line token holds `mcp` and the admin scopes at most and can never
//! reach inference.

use std::collections::BTreeSet;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use litellm_domain::ids::{TeamId, UserId};
use litellm_domain::oauth::device::{
    PollVerdict, UserCode, expires_in, slow_down, user_code_alphabet,
};
use litellm_domain::oauth::grant::GrantKind;
use litellm_domain::oauth::scope::{OAuthScope, minimize_cli};
use litellm_ports::clock::{Clock, SecretRng};
use litellm_ports::oauth::GrantRepo;
use litellm_ports::secrets::SubkeyPurpose;
use litellm_ports::sessions::{FlowKind, FlowStore};
use litellm_util::secret::SecretValue;
use serde::{Deserialize, Serialize};
use url::Url;

use super::authorize::UserTeams;
use super::grants::{GrantService, IssuedTokens, NewGrant};
use super::registration::ClientResolver;
use super::{
    OAuthConfig, OAuthError, OAuthErrorKind, Sealer, SharedKeys, random_token, sha256_hex,
};

const DEVICE_AAD_PREFIX: &str = "lgw-oauth-device-v1|";
const USER_CODE_INDEX: &str = "uc:";
const FAILURE_INDEX: &str = "ucfail:";
/// Wrong user codes one user may enter inside `FAILURE_WINDOW` before the user is locked out.
const MAX_FAILURES: u32 = 10;
const FAILURE_WINDOW: Duration = Duration::from_secs(15 * 60);
const USER_CODE_LEN: usize = 8;

#[derive(Serialize, Deserialize)]
enum DeviceStatus {
    Pending,
    Approved { user: String, team: String },
    Denied,
}

#[derive(Serialize, Deserialize)]
struct DeviceRecord {
    client_wire: String,
    scopes: Vec<String>,
    user_code: String,
    status: DeviceStatus,
    interval_secs: u64,
    last_poll: i64,
    expires_at: i64,
}

/// What `POST /oauth/device_authorization` answers.
#[derive(Debug, Clone)]
pub struct DeviceStart {
    pub device_code: SecretValue,
    pub user_code: String,
    pub verification_uri: String,
    pub verification_uri_complete: String,
    pub expires_in: Duration,
    pub interval: Duration,
}

/// What the verification page shows about the code the user typed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DevicePrompt {
    pub client_name: String,
    pub scopes: Vec<String>,
    pub teams: Vec<super::authorize::TeamChoice>,
}

pub struct DeviceService<C, F, G, T> {
    clients: Arc<C>,
    flows: F,
    grants: Arc<GrantService<G>>,
    teams: T,
    sealer: Sealer<SharedKeys>,
    rng: Arc<dyn SecretRng>,
    clock: Arc<dyn Clock>,
    cfg: Arc<OAuthConfig>,
}

impl<C, F, G, T> DeviceService<C, F, G, T>
where
    C: ClientResolver,
    F: FlowStore,
    G: GrantRepo,
    T: UserTeams,
{
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        clients: Arc<C>,
        flows: F,
        grants: Arc<GrantService<G>>,
        teams: T,
        keys: SharedKeys,
        rng: Arc<dyn SecretRng>,
        clock: Arc<dyn Clock>,
        cfg: Arc<OAuthConfig>,
    ) -> DeviceService<C, F, G, T> {
        DeviceService {
            clients,
            flows,
            grants,
            teams,
            sealer: Sealer::new(keys, SubkeyPurpose::OAuthFlow),
            rng,
            clock,
            cfg,
        }
    }

    fn user_code(&self) -> Result<UserCode, OAuthError> {
        let alphabet = user_code_alphabet().len();
        let limit = 256 - 256 % alphabet;
        let mut picked: Vec<usize> = Vec::with_capacity(USER_CODE_LEN);
        while picked.len() < USER_CODE_LEN {
            let mut bytes = [0_u8; 32];
            self.rng.fill(&mut bytes);
            let wanted = USER_CODE_LEN - picked.len();
            picked.extend(
                bytes
                    .iter()
                    .map(|byte| usize::from(*byte))
                    .filter(|value| *value < limit)
                    .map(|value| value % alphabet)
                    .take(wanted),
            );
        }
        let indices: [usize; USER_CODE_LEN] =
            picked.try_into().map_err(|_| OAuthError::server_error())?;
        UserCode::from_indices(indices).ok_or_else(OAuthError::server_error)
    }

    fn aad(key: &str) -> Vec<u8> {
        format!("{DEVICE_AAD_PREFIX}{key}").into_bytes()
    }

    async fn store(&self, key: &str, record: &DeviceRecord) -> Result<(), OAuthError> {
        let remaining =
            u64::try_from(record.expires_at - self.clock.now().as_second()).unwrap_or(0);
        if remaining == 0 {
            return Ok(());
        }
        let plain = serde_json::to_vec(record).map_err(|_| OAuthError::server_error())?;
        let sealed = self.sealer.seal(&Self::aad(key), &plain)?;
        self.flows
            .put(
                FlowKind::DeviceCode,
                key,
                &sealed,
                Duration::from_secs(remaining),
            )
            .await
            .map_err(|_| OAuthError::unavailable())
    }

    async fn read(&self, key: &str, consume: bool) -> Result<Option<DeviceRecord>, OAuthError> {
        let sealed = if consume {
            self.flows.take(FlowKind::DeviceCode, key).await
        } else {
            self.flows.peek(FlowKind::DeviceCode, key).await
        }
        .map_err(|_| OAuthError::unavailable())?;
        let Some(sealed) = sealed else {
            return Ok(None);
        };
        let Some(plain) = self.sealer.open(&Self::aad(key), &sealed)? else {
            return Ok(None);
        };
        Ok(serde_json::from_slice(&plain).ok())
    }

    /// Starts a device authorization for a command line client.
    pub async fn start(
        &self,
        client_id: &str,
        requested: Option<&str>,
    ) -> Result<DeviceStart, OAuthError> {
        let client = self.clients.resolve(client_id).await?;
        let parsed = requested
            .unwrap_or_default()
            .split_whitespace()
            .map(|raw| {
                OAuthScope::from_str(raw)
                    .map_err(|()| OAuthError::new(OAuthErrorKind::InvalidScope, "an unknown scope"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let requested = if parsed.is_empty() {
            vec![
                OAuthScope::AdminRead,
                OAuthScope::AdminWrite,
                OAuthScope::Mcp,
            ]
        } else {
            parsed
        };
        let granted = minimize_cli(
            &requested,
            &[
                OAuthScope::Mcp,
                OAuthScope::AdminRead,
                OAuthScope::AdminWrite,
            ],
        );
        if granted.is_empty() || granted.len() != requested.len() {
            return Err(OAuthError::new(
                OAuthErrorKind::InvalidScope,
                "a command line login may hold only mcp, admin:read and admin:write",
            ));
        }
        let now = self.clock.now().as_second();
        let lifetime = expires_in();
        let device_code = SecretValue::new(random_token(self.rng.as_ref()));
        let user_code = self.user_code()?;
        let record = DeviceRecord {
            client_wire: client.wire_id,
            scopes: granted.iter().map(OAuthScope::wire).collect(),
            user_code: user_code.canonical().to_owned(),
            status: DeviceStatus::Pending,
            interval_secs: self.cfg.device_interval.as_secs(),
            last_poll: now,
            expires_at: now.saturating_add(i64::try_from(lifetime.as_secs()).unwrap_or(0)),
        };
        let device_key = sha256_hex(device_code.expose());
        self.store(&device_key, &record).await?;
        self.flows
            .put(
                FlowKind::DeviceCode,
                &format!("{USER_CODE_INDEX}{}", user_code.canonical()),
                device_key.as_bytes(),
                lifetime,
            )
            .await
            .map_err(|_| OAuthError::unavailable())?;
        let verification_uri = self.cfg.url("authorize/device");
        let mut complete = Url::parse(&verification_uri).map_err(|_| OAuthError::server_error())?;
        complete
            .query_pairs_mut()
            .append_pair("user_code", &user_code.display());
        tracing::info!(event = "oauth_device_authorization_started", client = %client_id);
        Ok(DeviceStart {
            device_code,
            user_code: user_code.display(),
            verification_uri,
            verification_uri_complete: complete.to_string(),
            expires_in: lifetime,
            interval: self.cfg.device_interval,
        })
    }

    async fn failures(&self, user: UserId) -> Result<u32, OAuthError> {
        let key = format!("{FAILURE_INDEX}{user}");
        let stored = self
            .flows
            .peek(FlowKind::DeviceCode, &key)
            .await
            .map_err(|_| OAuthError::unavailable())?;
        Ok(stored
            .and_then(|bytes| String::from_utf8(bytes).ok())
            .and_then(|text| text.parse().ok())
            .unwrap_or(0))
    }

    async fn record_failure(&self, user: UserId, count: u32) -> Result<(), OAuthError> {
        self.flows
            .put(
                FlowKind::DeviceCode,
                &format!("{FAILURE_INDEX}{user}"),
                count.saturating_add(1).to_string().as_bytes(),
                FAILURE_WINDOW,
            )
            .await
            .map_err(|_| OAuthError::unavailable())
    }

    /// The record behind a user code the logged in `user` typed. A wrong code counts against the
    /// user; after `MAX_FAILURES` the user is locked out until the window passes, which keeps the
    /// code space out of reach of guessing.
    async fn find(&self, user: UserId, typed: &str) -> Result<(String, DeviceRecord), OAuthError> {
        let failures = self.failures(user).await?;
        if failures >= MAX_FAILURES {
            return Err(OAuthError::access_denied(
                "too many wrong codes, try again later",
            ));
        }
        let wrong = || OAuthError::invalid_grant("the code is not valid");
        let Some(code) = UserCode::parse(typed) else {
            self.record_failure(user, failures).await?;
            return Err(wrong());
        };
        let index = self
            .flows
            .peek(
                FlowKind::DeviceCode,
                &format!("{USER_CODE_INDEX}{}", code.canonical()),
            )
            .await
            .map_err(|_| OAuthError::unavailable())?;
        let device_key = index.and_then(|bytes| String::from_utf8(bytes).ok());
        let record = match &device_key {
            Some(key) => self.read(key, false).await?,
            None => None,
        };
        match (device_key, record) {
            (Some(key), Some(record)) if record.expires_at > self.clock.now().as_second() => {
                Ok((key, record))
            }
            _ => {
                self.record_failure(user, failures).await?;
                Err(wrong())
            }
        }
    }

    /// The verification page for the typed code.
    pub async fn prompt(&self, user: UserId, typed: &str) -> Result<DevicePrompt, OAuthError> {
        let (_, record) = self.find(user, typed).await?;
        let client_name = self
            .clients
            .resolve(&record.client_wire)
            .await?
            .name
            .unwrap_or(record.client_wire);
        Ok(DevicePrompt {
            client_name,
            scopes: record.scopes,
            teams: self.teams.teams(user).await?,
        })
    }

    /// Approves or denies the typed code for `user`. The caller has checked the login session and
    /// the CSRF token.
    pub async fn decide(
        &self,
        user: UserId,
        typed: &str,
        team_choice: Option<TeamId>,
        approve: bool,
    ) -> Result<(), OAuthError> {
        let (key, mut record) = self.find(user, typed).await?;
        if !matches!(record.status, DeviceStatus::Pending) {
            return Err(OAuthError::invalid_grant("the code was already used"));
        }
        record.status = if approve {
            let teams = self.teams.teams(user).await?;
            let team = match (team_choice, teams.as_slice()) {
                (Some(choice), _) if teams.iter().any(|team| team.id == choice) => choice,
                (Some(_), _) => {
                    return Err(OAuthError::access_denied(
                        "the team is not one of the user's",
                    ));
                }
                (None, [only]) => only.id,
                (None, []) => return Err(OAuthError::access_denied("the user belongs to no team")),
                (None, _) => return Err(OAuthError::invalid_request("a team must be chosen")),
            };
            DeviceStatus::Approved {
                user: user.to_string(),
                team: team.to_string(),
            }
        } else {
            DeviceStatus::Denied
        };
        self.store(&key, &record).await?;
        // The typed code is spent: it names no device any more.
        self.flows
            .take(
                FlowKind::DeviceCode,
                &format!("{USER_CODE_INDEX}{}", record.user_code),
            )
            .await
            .map_err(|_| OAuthError::unavailable())?;
        tracing::info!(event = "oauth_device_authorization_decided", %user, approved = approve);
        Ok(())
    }

    /// One poll of the device code. A client that polls faster than the announced interval is
    /// told to slow down and the interval grows; a pending code is `authorization_pending`; an
    /// approved one is redeemed exactly once.
    pub async fn poll(
        &self,
        client_id: &str,
        device_code: &SecretValue,
    ) -> Result<IssuedTokens, OAuthError> {
        let client = self.clients.resolve(client_id).await?;
        let key = sha256_hex(device_code.expose());
        let mut record = self
            .read(&key, false)
            .await?
            .ok_or_else(|| OAuthError::invalid_grant("the device code is not valid"))?;
        let now = self.clock.now();
        if record.client_wire != client.wire_id {
            return Err(OAuthError::invalid_grant("the device code is not valid"));
        }
        if record.expires_at <= now.as_second() {
            self.read(&key, true).await?;
            return Err(OAuthError::new(
                OAuthErrorKind::ExpiredToken,
                "the device code expired",
            ));
        }
        let last = jiff::Timestamp::from_second(record.last_poll)
            .map_err(|_| OAuthError::server_error())?;
        record.last_poll = now.as_second();
        if let PollVerdict::SlowDown { new_interval } =
            slow_down(Duration::from_secs(record.interval_secs), last, now)
        {
            record.interval_secs = new_interval.as_secs();
            self.store(&key, &record).await?;
            return Err(OAuthError::new(OAuthErrorKind::SlowDown, "poll less often"));
        }
        match record.status {
            DeviceStatus::Pending => {
                self.store(&key, &record).await?;
                Err(OAuthError::new(
                    OAuthErrorKind::AuthorizationPending,
                    "the user has not decided yet",
                ))
            }
            DeviceStatus::Denied => {
                self.read(&key, true).await?;
                Err(OAuthError::access_denied("the user denied the request"))
            }
            DeviceStatus::Approved { user, team } => {
                // Whoever takes the record issues the grant; a concurrent poll finds nothing.
                let Some(taken) = self.read(&key, true).await? else {
                    return Err(OAuthError::invalid_grant("the device code is not valid"));
                };
                let invalid = || OAuthError::server_error();
                let user = UserId::from_str(&user).map_err(|_| invalid())?;
                let team = TeamId::from_str(&team).map_err(|_| invalid())?;
                let scopes = taken
                    .scopes
                    .iter()
                    .map(|raw| OAuthScope::from_str(raw).map_err(|()| invalid()))
                    .collect::<Result<BTreeSet<_>, _>>()?;
                let audience = Url::parse(&self.cfg.url("mcp")).map_err(|_| invalid())?;
                self.grants
                    .issue(NewGrant {
                        user,
                        client: &client,
                        team,
                        key: None,
                        kind: GrantKind::Cli,
                        scopes,
                        audience,
                    })
                    .await
            }
        }
    }
}
