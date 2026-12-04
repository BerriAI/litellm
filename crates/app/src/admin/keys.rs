//! Key use cases: issue, rotate, claim, revoke, block, unblock (design §6.1, §8.11, §8.11.3;
//! plan Task 16, D18, D27, D28).
//!
//! Every use case authorizes first against the target built from database rows (a missing or
//! foreign id is `Forbidden` to anyone but a platform-wide key writer). Because the caller of an
//! issuing use case receives the key's plaintext, and a key acts with its owner's roles, the
//! actor must also be the owner or outrank it: `may_manage_member` for another user, the role
//! ceiling for a ServiceAccount's bound role. Issuing then checks the idempotency record
//! (`IdempotencyMismatch` → 422, a committed issue → `SecretAlreadyIssued`), renders the key
//! from the injected [`SecretRng`], and lets one repository transaction persist only its hash
//! and prefix together with the idempotency record. The plaintext is returned once.

use std::collections::BTreeSet;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use ipnet::IpNet;
use jiff::Timestamp;
use litellm_domain::admission::tags::{check_key_tags, validate_tag_name};
use litellm_domain::authz::{
    Action, AdminResource, AuthMethod, Caller, Decision, KeyScope, Role, Subject, Target,
    authorize, may_manage_member, role_ceiling_allows,
};
use litellm_domain::controls::is_cache_control_name;
use litellm_domain::identity::network::{
    allowlist_entry_valid, cidrs_within, route_pattern_valid, route_pattern_within,
};
use litellm_domain::ids::{
    AgentId, ApiKeyId, EventId, OrgId, ProjectId, ServiceAccountId, TeamId, UserId,
};
use litellm_domain::keys::{KeyFormatError, RotationPolicy, parse_key, render_key};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::license::gate::GatedConfig;
use litellm_domain::limits::LimitPolicy;
use litellm_domain::platform::limits::{
    MAX_ALLOWED_SEARCH_TOOLS, MAX_BOUND_POLICIES, MAX_BOUND_PROMPTS,
};
use litellm_domain::platform::policy::wire::valid_policy_name;
use litellm_domain::platform::prompt::template::valid_name as valid_prompt_name;
use litellm_domain::platform::search::valid_name as valid_search_tool_name;
use litellm_domain::state::api_key::BlockReason;
use litellm_ports::clock::{Clock, IdGen, SecretRng};
use litellm_ports::idempotency::{IdemState, IdempotencyKey, IdempotencyRepo, RequiredPolicy};
use litellm_ports::keys::{
    Issued, IssuedSecret, KeyError, KeyIssue, KeyIssuedHook, KeyKind, KeyNetworkUse, KeyOrigin,
    KeyOwner, KeyRepo, KeyWrite, NewKey, ReplaceScope, StoredKey,
};
use litellm_ports::license::LicenseRepo;
use litellm_ports::tenancy::{Actor, LimitTarget, TenancyError, TenancyRepo};
use litellm_util::secret::SecretValue;
use zeroize::Zeroizing;

use super::idempotent::{principal_id, request_digest, resolve};
use super::tenancy::{audit_entry, hide_missing};
use crate::auth::KeyNetwork;
use crate::license::{Gate, GatedConfigEntry, GatedConfigSource, GatedObject, LicenseError};

/// Random bytes drawn per key part; rejection sampling keeps 31 of every 32 bytes on average.
const PREFIX_BYTES: usize = 32;
const SECRET_BYTES: usize = 96;
/// Draws before giving up on rendering (each draw fails with negligible probability).
const RENDER_ATTEMPTS: usize = 4;
/// How long a playground key lives (§8.11.3): the console re-requests one when it runs out.
const PLAYGROUND_TTL: Duration = Duration::from_secs(3600);
/// The name every playground key carries.
const PLAYGROUND_KEY_NAME: &str = "playground";
/// How long a CLI login key lives unless `[keys] cli_login_ttl` says otherwise (§8.11.3).
pub const CLI_LOGIN_DEFAULT_TTL: Duration = Duration::from_secs(30 * 86_400);
/// The longest a CLI login key may live: such a key never has an unlimited lifetime.
pub const CLI_LOGIN_MAX_TTL: Duration = Duration::from_secs(365 * 86_400);
/// Longest accepted key name of a CLI login key.
const CLI_LOGIN_NAME_MAX: usize = 200;

/// Who a requested key belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OwnerRef {
    User(UserId),
    ServiceAccount(ServiceAccountId),
}

/// A key as requested; the ServiceAccount's role and `key:claim_self` scope are added from the
/// database.
#[derive(Debug, Clone, PartialEq)]
pub struct KeyRequest {
    pub team: TeamId,
    pub project: Option<ProjectId>,
    pub owner: OwnerRef,
    pub name: String,
    pub scopes: BTreeSet<KeyScope>,
    pub allowed_models: Vec<String>,
    /// The prompts the key may reference; empty = none (fail closed).
    pub allowed_prompts: Vec<String>,
    /// The search tools the key may use; empty = every tool unless the organization requires each layer to list its tools.
    pub allowed_search_tools: Vec<String>,
    /// The policies attached directly to the key (§8.23.2); attaching any needs `scoped_policies`.
    pub policies: Vec<String>,
    pub allowed_tags: Vec<String>,
    pub default_tags: Vec<String>,
    pub limit_policy: Option<LimitPolicy>,
    pub expires_at: Option<Timestamp>,
    pub rotation_interval: Option<Duration>,
    /// The client IPs the key may be used from (`scoped_ip_allowlist`); `None` is unconfigured.
    pub allowed_cidrs: Option<Vec<IpNet>>,
    /// The routes the key may call (`key_route_acl`); `None` allows every route.
    pub allowed_routes: Option<Vec<String>>,
    /// The cache controls the key may set on a request (`cache_control_check`); `None` allows
    /// every cache control, an empty list none.
    pub allowed_cache_controls: Option<Vec<String>>,
}

/// A freshly minted playground key: the one response that carries its plaintext.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaygroundKey {
    pub key: ApiKeyId,
    pub secret: SecretValue,
    pub expires_at: Timestamp,
}

/// A freshly minted CLI login key: the one response that carries its plaintext.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliLoginKey {
    pub key: ApiKeyId,
    pub secret: SecretValue,
    pub expires_at: Timestamp,
    pub scopes: BTreeSet<KeyScope>,
    /// The earlier keys of the same owner and name that this issue revoked.
    pub replaced: Vec<ApiKeyId>,
}

/// The persistence a [`Keys`] works over.
pub struct KeyStores<R, I, T> {
    pub repo: R,
    pub idempotency: I,
    pub tenancy: T,
}

/// Key management over its repositories, the key-material source, time and ids.
pub struct Keys<R, I, T, S, C, G, L> {
    repo: R,
    idempotency: I,
    tenancy: T,
    rng: S,
    clock: C,
    ids: G,
    policy: RotationPolicy,
    gate: Gate<L, G>,
    issued_hook: Option<Arc<dyn KeyIssuedHook>>,
    cli_login_ttl: Duration,
}

impl<R, I, T, S, C, G, L> Keys<R, I, T, S, C, G, L>
where
    R: KeyRepo,
    I: IdempotencyRepo,
    T: TenancyRepo,
    S: SecretRng,
    C: Clock,
    G: IdGen + 'static,
    L: LicenseRepo + 'static,
{
    pub fn new(
        stores: KeyStores<R, I, T>,
        rng: S,
        clock: C,
        ids: G,
        policy: RotationPolicy,
        gate: Gate<L, G>,
    ) -> Self {
        let KeyStores {
            repo,
            idempotency,
            tenancy,
        } = stores;
        Self {
            repo,
            idempotency,
            tenancy,
            rng,
            clock,
            ids,
            policy,
            gate,
            issued_hook: None,
            cli_login_ttl: CLI_LOGIN_DEFAULT_TTL,
        }
    }

    /// Sets the lifetime of CLI login keys; zero and anything beyond [`CLI_LOGIN_MAX_TTL`] are
    /// refused, because such a key never lives forever.
    pub fn with_cli_login_ttl(mut self, ttl: Duration) -> Result<Self, KeyError> {
        if ttl.is_zero() || ttl > CLI_LOGIN_MAX_TTL {
            return Err(KeyError::Validation(
                "the CLI login key lifetime must be positive and at most 365 days".to_owned(),
            ));
        }
        self.cli_login_ttl = ttl;
        Ok(self)
    }

    /// Runs `hook` with the plaintext of every key issued, rotated or claimed once its
    /// transaction has committed.
    pub fn with_issued_hook(mut self, hook: Arc<dyn KeyIssuedHook>) -> Self {
        self.issued_hook = Some(hook);
        self
    }

    /// Issues a key (`keys:write` at its team or project; a member only for themselves).
    pub async fn create(
        &self,
        actor: &Actor,
        req: KeyRequest,
        idem_key: &str,
        request: &serde_json::Value,
    ) -> Result<Issued, KeyError> {
        self.issue(actor, req, None, idem_key, request).await
    }

    /// Issues a key that acts as `agent` (§8.23.7): everything `create` requires, and the actor
    /// must also manage the agent (`agents:write` at its owner), which must be the organization's
    /// own or a gateway-wide one.
    pub async fn create_agent(
        &self,
        actor: &Actor,
        agent: AgentId,
        req: KeyRequest,
        idem_key: &str,
        request: &serde_json::Value,
    ) -> Result<Issued, KeyError> {
        self.issue(actor, req, Some(agent), idem_key, request).await
    }

    async fn issue(
        &self,
        actor: &Actor,
        req: KeyRequest,
        agent: Option<AgentId>,
        idem_key: &str,
        request: &serde_json::Value,
    ) -> Result<Issued, KeyError> {
        let now = self.clock.now();
        validate_request(&req, now)?;
        let idem = match agent {
            None => idempotency_key(actor, "create", None, idem_key, request)?,
            Some(agent) => idempotency_key(
                actor,
                "create_agent",
                None,
                idem_key,
                &serde_json::json!({"agent_id": agent, "request": request}),
            )?,
        };
        let scope = req
            .project
            .map_or(LimitTarget::Team(req.team), LimitTarget::Project);
        let place = self
            .tenancy
            .load_target(scope)
            .await
            .map_err(|e| hide(actor, e.into()))?;
        let (owner, scopes, sa_team) = match req.owner {
            OwnerRef::User(user) => {
                if req.scopes.contains(&KeyScope::KeyClaimSelf) {
                    return Err(KeyError::Validation(
                        "`key:claim_self` is reserved for ServiceAccount keys".to_owned(),
                    ));
                }
                (KeyOwner::User(user), req.scopes, None)
            }
            OwnerRef::ServiceAccount(sa) => {
                let info = self
                    .repo
                    .service_account(sa)
                    .await
                    .map_err(|e| hide(actor, e))?;
                // A ServiceAccount's key is always able to claim its own successor (§6.1).
                let mut scopes = req.scopes;
                scopes.insert(KeyScope::KeyClaimSelf);
                (
                    KeyOwner::ServiceAccount(sa, info.role),
                    scopes,
                    Some(info.team),
                )
            }
        };
        let target = Target {
            owner_user: owner_user(&owner),
            ..place
        };
        permit_key(actor, Action::Write(AdminResource::Keys), &target)?;
        if let Some(agent) = agent {
            self.check_agent(actor, agent, target.org).await?;
        }
        // Stated ids must be the ones the rows say (checked after authorization).
        if target.team != Some(req.team) || sa_team.is_some_and(|t| t != req.team) {
            return Err(KeyError::Forbidden);
        }
        self.check_owner(actor, &owner, &target).await?;
        self.check_tags(actor, req.team, &req.allowed_tags, &req.default_tags)
            .await?;
        let caller = self.caller_network(actor).await?;
        let KeyNetwork {
            cidrs: allowed_cidrs,
            routes: allowed_routes,
            ..
        } = confine(
            &caller,
            req.allowed_cidrs.clone(),
            req.allowed_routes.clone(),
        )?;
        self.check_replay(&idem).await?;
        let id = ApiKeyId::new(self.ids.ulid());
        self.gate_network(
            actor,
            target.org,
            id,
            allowed_cidrs.as_deref(),
            allowed_routes.as_deref(),
        )
        .await?;
        self.gate_names(
            actor,
            target.org,
            id,
            (FeatureId::ScopedPrompts, &req.allowed_prompts),
        )
        .await?;
        self.gate_names(
            actor,
            target.org,
            id,
            (FeatureId::ScopedPolicies, &req.policies),
        )
        .await?;
        let k = NewKey {
            id,
            team: req.team,
            project: req.project,
            owner,
            name: req.name,
            scopes,
            allowed_models: req.allowed_models,
            allowed_prompts: req.allowed_prompts,
            allowed_search_tools: req.allowed_search_tools,
            policies: req.policies,
            allowed_tags: req.allowed_tags,
            default_tags: req.default_tags,
            limit_policy: req.limit_policy,
            expires_at: req.expires_at,
            rotation_interval: req.rotation_interval,
            allowed_cidrs,
            allowed_routes,
            agent,
            allowed_cache_controls: req.allowed_cache_controls,
            kind: KeyKind::Standard,
            origin: KeyOrigin::Manual,
        };
        let (secret, s) = self.render()?;
        self.repo
            .create(&self.write(actor, now), &k, &s, &idem)
            .await?;
        tracing::info!(event = "key_issued", key = %id, prefix = %s.prefix);
        self.notify_issued(target.org, Some(req.team), id, &secret)
            .await;
        Ok(Issued { key: id, secret })
    }

    /// Mints the caller's playground key for `team` (§8.11.3): scopes `inference` and `mcp`, one
    /// hour to live, bound by the owner's own budgets and limits. Only a signed-in console user
    /// asks, for themselves and for a team they could issue their own key in; every other caller,
    /// and a team they cannot see, is refused. The caller's earlier playground key for the team
    /// is revoked in the same transaction, so at most one is ever live.
    pub async fn issue_playground(
        &self,
        actor: &Actor,
        team: TeamId,
    ) -> Result<PlaygroundKey, KeyError> {
        let Caller::Session { user } = actor.subject.caller else {
            return Err(KeyError::Forbidden);
        };
        let now = self.clock.now();
        let place = self
            .tenancy
            .load_target(LimitTarget::Team(team))
            .await
            .map_err(|e| hide(actor, e.into()))?;
        let target = Target {
            owner_user: Some(user),
            ..place
        };
        permit_key(actor, Action::Write(AdminResource::Keys), &target)?;
        if target.team != Some(team) {
            return Err(KeyError::Forbidden);
        }
        let expires_at = now
            .checked_add(PLAYGROUND_TTL)
            .map_err(|e| KeyError::Validation(e.to_string()))?;
        let id = ApiKeyId::new(self.ids.ulid());
        let key = user_key(
            id,
            team,
            user,
            PLAYGROUND_KEY_NAME,
            BTreeSet::from([KeyScope::Inference, KeyScope::Mcp]),
            expires_at,
            KeyOrigin::Playground,
        );
        let (secret, s) = self.render()?;
        let next_write = || self.write(actor, now);
        let revoked = self
            .repo
            .replace_session_key(&next_write(), &key, &s, ReplaceScope::SameTeam, &next_write)
            .await?;
        tracing::info!(
            event = "playground_key_issued", key = %id, prefix = %s.prefix,
            replaced = revoked.len()
        );
        Ok(PlaygroundKey {
            key: id,
            secret,
            expires_at,
        })
    }

    /// Mints the CLI login key of the calling user for `team` under the name
    /// `integration:<agent>:<host>` (design §8.11.3, §8.27.1): scopes `inference`, plus `admin:read`
    /// when asked for and the user's own roles grant admin reads there; never more than the
    /// user's roles allow nor than the token that asks carries. Only a console session or a gateway
    /// OAuth access token of the CLI login flow asks, for themselves and for a team they could
    /// issue their own key in; a virtual key, the master key or any other external caller is
    /// refused. The user's earlier key of that name, in any team, is revoked in the same
    /// transaction, and the key expires after the configured lifetime.
    pub async fn issue_cli_login(
        &self,
        actor: &Actor,
        team: TeamId,
        name: &str,
        admin_read: bool,
    ) -> Result<CliLoginKey, KeyError> {
        let user = cli_login_user(&actor.subject.caller).ok_or(KeyError::Forbidden)?;
        validate_integration_name(name)?;
        let now = self.clock.now();
        let place = self
            .tenancy
            .load_target(LimitTarget::Team(team))
            .await
            .map_err(|e| hide(actor, e.into()))?;
        let target = Target {
            owner_user: Some(user),
            ..place
        };
        permit_key(actor, Action::Write(AdminResource::Keys), &target)?;
        if target.team != Some(team) {
            return Err(KeyError::Forbidden);
        }
        let scopes = cli_login_scopes(actor, user, &target, admin_read)?;
        let expires_at = now
            .checked_add(self.cli_login_ttl)
            .map_err(|e| KeyError::Validation(e.to_string()))?;
        let id = ApiKeyId::new(self.ids.ulid());
        let key = user_key(
            id,
            team,
            user,
            name,
            scopes.clone(),
            expires_at,
            KeyOrigin::CliLogin,
        );
        let (secret, s) = self.render()?;
        let next_write = || self.write(actor, now);
        let replaced = self
            .repo
            .replace_session_key(&next_write(), &key, &s, ReplaceScope::AnyTeam, &next_write)
            .await?;
        tracing::info!(
            event = "cli_login_key_issued", key = %id, prefix = %s.prefix, user = %user,
            team = %team, name, admin_read = scopes.contains(&KeyScope::AdminRead),
            replaced = replaced.len()
        );
        Ok(CliLoginKey {
            key: id,
            secret,
            expires_at,
            scopes,
            replaced,
        })
    }

    /// Rotates an `active` key (`keys:rotate` at it): the successor keeps its owner and bound
    /// role, the predecessor stays usable through the grace period.
    pub async fn rotate(
        &self,
        actor: &Actor,
        predecessor: ApiKeyId,
        idem_key: &str,
        request: &serde_json::Value,
    ) -> Result<Issued, KeyError> {
        let now = self.clock.now();
        let idem = idempotency_key(actor, "rotate", Some(predecessor), idem_key, request)?;
        let stored = self.load(actor, predecessor).await?;
        permit_key(actor, Action::RotateKey, &stored.target)?;
        self.check_owner(actor, &stored.owner, &stored.target)
            .await?;
        self.check_stored_tags(actor, &stored).await?;
        self.check_stored_network(actor, &stored).await?;
        self.check_replay(&idem).await?;
        let id = ApiKeyId::new(self.ids.ulid());
        let (secret, s) = self.render()?;
        let grace_until = grace_until(now, &self.policy)?;
        self.repo
            .rotate(
                &self.write(actor, now),
                predecessor,
                id,
                &s,
                grace_until,
                &idem,
            )
            .await?;
        tracing::info!(event = "key_rotated", key = %id, %predecessor, prefix = %s.prefix);
        self.notify_issued(stored.target.org, stored.target.team, id, &secret)
            .await;
        Ok(Issued { key: id, secret })
    }

    /// Claims a pending successor (ruling D27-a): its owner, or an actor who may issue keys for
    /// that owner (`keys:claim` follows `keys:write`, with the same owner ceiling); a
    /// ServiceAccount's predecessor key claims only its own successor with `key:claim_self`.
    pub async fn claim(
        &self,
        actor: &Actor,
        pending: ApiKeyId,
        idem_key: &str,
        request: &serde_json::Value,
    ) -> Result<Issued, KeyError> {
        let now = self.clock.now();
        let idem = idempotency_key(actor, "claim", Some(pending), idem_key, request)?;
        let stored = self.load(actor, pending).await?;
        // A claim acts for the predecessor: `key:claim_self` matches the caller against it.
        let target = Target {
            key: stored.predecessor,
            ..stored.target
        };
        permit_key(actor, Action::ClaimKey, &target)?;
        self.check_owner(actor, &stored.owner, &target).await?;
        self.check_stored_tags(actor, &stored).await?;
        self.check_stored_network(actor, &stored).await?;
        self.check_replay(&idem).await?;
        let (secret, s) = self.render()?;
        let grace_until = grace_until(now, &self.policy)?;
        self.repo
            .claim(&self.write(actor, now), pending, &s, grace_until, &idem)
            .await?;
        tracing::info!(event = "key_claimed", key = %pending, prefix = %s.prefix);
        self.notify_issued(stored.target.org, stored.target.team, pending, &secret)
            .await;
        Ok(Issued {
            key: pending,
            secret,
        })
    }

    /// Revokes a key, or cancels a pending claim (`keys:write` at it, over its owner).
    pub async fn revoke(&self, actor: &Actor, key: ApiKeyId) -> Result<(), KeyError> {
        self.authorized_change(actor, key).await?;
        self.repo
            .revoke(&self.write(actor, self.clock.now()), key)
            .await
    }

    /// Blocks a key by administrative decision (`keys:write` at it, over its owner).
    pub async fn block(&self, actor: &Actor, key: ApiKeyId) -> Result<(), KeyError> {
        self.authorized_change(actor, key).await?;
        self.repo
            .block(
                &self.write(actor, self.clock.now()),
                key,
                BlockReason::Admin,
            )
            .await
    }

    /// Lifts the administrative block; an owner-disabled block stays (§6.6). The owner never
    /// lifts an administrative block on its own key: the actor must outrank the owner.
    pub async fn unblock(&self, actor: &Actor, key: ApiKeyId) -> Result<(), KeyError> {
        let stored = self.authorized_change(actor, key).await?;
        if self.actor_owns(actor, &stored.owner).await? {
            return Err(KeyError::Forbidden);
        }
        self.repo
            .unblock(
                &self.write(actor, self.clock.now()),
                key,
                BlockReason::Admin,
            )
            .await
    }

    async fn load(&self, actor: &Actor, id: ApiKeyId) -> Result<StoredKey, KeyError> {
        self.repo.load(id).await.map_err(|e| hide(actor, e))
    }

    /// The key, after `actor` may write it (`keys:write` at it) and is or outranks its owner.
    async fn authorized_change(&self, actor: &Actor, key: ApiKeyId) -> Result<StoredKey, KeyError> {
        let stored = self.load(actor, key).await?;
        permit_key(actor, Action::Write(AdminResource::Keys), &stored.target)?;
        self.check_owner(actor, &stored.owner, &stored.target)
            .await?;
        Ok(stored)
    }

    /// Whether `actor` is the key owner itself: its user, or a key of the same ServiceAccount.
    async fn actor_owns(&self, actor: &Actor, owner: &KeyOwner) -> Result<bool, KeyError> {
        match (owner, &actor.subject.caller) {
            (KeyOwner::User(user), _) => Ok(caller_user(actor) == Some(*user)),
            (
                KeyOwner::ServiceAccount(..),
                Caller::Session { .. } | Caller::External { .. } | Caller::MasterKey,
            ) => Ok(false),
            (KeyOwner::ServiceAccount(sa, _), Caller::Key { key, .. }) => {
                match self.repo.load(*key).await {
                    Ok(caller) => {
                        Ok(matches!(caller.owner, KeyOwner::ServiceAccount(own, _) if own == *sa))
                    }
                    Err(KeyError::NotFound) => Ok(false),
                    Err(e) => Err(e),
                }
            }
        }
    }

    /// The agent a key may act as: the caller manages it, and it is the organization's own or
    /// gateway-wide. A missing agent is `NotFound` only to a platform-wide key writer.
    async fn check_agent(
        &self,
        actor: &Actor,
        agent: AgentId,
        key_org: Option<OrgId>,
    ) -> Result<(), KeyError> {
        let owner = self
            .repo
            .agent_owner(agent)
            .await
            .map_err(|e| hide(actor, e))?;
        if owner.is_some() && owner != key_org {
            return Err(KeyError::Forbidden);
        }
        permit_key(
            actor,
            Action::Write(AdminResource::Agents),
            &Target {
                org: owner,
                ..Target::default()
            },
        )
    }

    /// The actor receives a secret that acts with `owner`'s roles: it must be that user,
    /// outrank every role the user holds at the key's scope, or hold a role at or above the
    /// ServiceAccount's bound role at that role's level of the key (its project for a
    /// `project_admin` role, so such a ServiceAccount owns only project keys).
    async fn check_owner(
        &self,
        actor: &Actor,
        owner: &KeyOwner,
        target: &Target,
    ) -> Result<(), KeyError> {
        let allowed = match owner {
            KeyOwner::User(user) if caller_user(actor) == Some(*user) => true,
            KeyOwner::User(user) => {
                let org = target.org.ok_or(KeyError::Forbidden)?;
                let member = self
                    .tenancy
                    .member_grants(*user, org)
                    .await
                    .map_err(|e| hide(actor, e.into()))?;
                may_manage_member(&actor.subject.grants, &member, target)
            }
            KeyOwner::ServiceAccount(_, role) => {
                let level = Target {
                    org: target.org,
                    team: target.team,
                    project: target.project.filter(|_| *role == Role::ProjectAdmin),
                    ..Target::default()
                };
                role_ceiling_allows(&actor.subject.grants, *role, &level)
            }
        };
        if allowed {
            Ok(())
        } else {
            Err(KeyError::Forbidden)
        }
    }

    /// The key's allowed and default tags must be allowed by its team and registered in its
    /// organization (domain `check_key_tags`, E-FR-1 ③); a key without tags reads nothing.
    async fn check_tags(
        &self,
        actor: &Actor,
        team: TeamId,
        allowed: &[String],
        default_tags: &[String],
    ) -> Result<(), KeyError> {
        if allowed.is_empty() && default_tags.is_empty() {
            return Ok(());
        }
        let tags = self
            .repo
            .team_tags(team)
            .await
            .map_err(|e| hide(actor, e))?;
        check_key_tags(allowed, default_tags, &tags.allowed, &tags.registered).map_err(|tag| {
            KeyError::Validation(format!(
                "tag `{tag}` is not an allowed tag of the key's team"
            ))
        })
    }

    /// [`check_tags`](Self::check_tags) of the tags a successor copies from `stored` (rotation and
    /// claim issue a secret for them under the team's current rules).
    async fn check_stored_tags(&self, actor: &Actor, stored: &StoredKey) -> Result<(), KeyError> {
        let team = stored.target.team.ok_or(KeyError::Forbidden)?;
        self.check_tags(actor, team, &stored.allowed_tags, &stored.default_tags)
            .await
    }

    /// The network controls of the key `actor` calls with; unrestricted for any other caller.
    async fn caller_network(&self, actor: &Actor) -> Result<KeyNetwork, KeyError> {
        let Caller::Key { key, .. } = &actor.subject.caller else {
            return Ok(KeyNetwork::default());
        };
        let caller = self.load(actor, *key).await?;
        Ok(KeyNetwork {
            cidrs: caller.allowed_cidrs,
            routes: caller.allowed_routes,
            ..KeyNetwork::default()
        })
    }

    /// A successor copies the network controls of `stored`; a restricted issuing key may only copy
    /// controls inside its own.
    async fn check_stored_network(
        &self,
        actor: &Actor,
        stored: &StoredKey,
    ) -> Result<(), KeyError> {
        let caller = self.caller_network(actor).await?;
        let KeyNetwork { cidrs, routes, .. } = confine(
            &caller,
            stored.allowed_cidrs.clone(),
            stored.allowed_routes.clone(),
        )?;
        if cidrs == stored.allowed_cidrs && routes == stored.allowed_routes {
            Ok(())
        } else {
            Err(KeyError::NetworkExceedsCaller)
        }
    }

    /// Runs the license gate for the allowlist and route ACL a new key carries; a key without
    /// either is core and never asks. A rotation or claim copies both from its predecessor and is
    /// not a new configuration, so it never asks either (L-3).
    async fn gate_network(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
        key: ApiKeyId,
        cidrs: Option<&[IpNet]>,
        routes: Option<&[String]>,
    ) -> Result<(), KeyError> {
        let object = GatedObject {
            kind: "api_key",
            id: key.to_string(),
            org,
        };
        if let Some(nets) = cidrs {
            let after = GatedConfig::Cidrs(nets.iter().map(IpNet::trunc).collect());
            self.gate
                .check_write(
                    actor,
                    FeatureId::ScopedIpAllowlist,
                    None,
                    Some(&after),
                    &object,
                )
                .await
                .map_err(gate_error)?;
        }
        if let Some(patterns) = routes {
            let after = GatedConfig::Routes(patterns.iter().cloned().collect());
            self.gate
                .check_write(actor, FeatureId::KeyRouteAcl, None, Some(&after), &object)
                .await
                .map_err(gate_error)?;
        }
        Ok(())
    }

    /// Runs the license gate for the names (prompts or policies) a new key is bound to; a key bound
    /// to none is core and never asks. A rotation or claim copies the list from its predecessor and
    /// never asks either.
    async fn gate_names(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
        key: ApiKeyId,
        (feature, names): (FeatureId, &[String]),
    ) -> Result<(), KeyError> {
        if names.is_empty() {
            return Ok(());
        }
        let object = GatedObject {
            kind: "api_key",
            id: key.to_string(),
            org,
        };
        let after = GatedConfig::Names(names.iter().cloned().collect());
        self.gate
            .check_write(actor, feature, None, Some(&after), &object)
            .await
            .map_err(gate_error)?;
        Ok(())
    }

    /// A live record of the same request means the issue already committed (409); one of a
    /// different request is a 422.
    async fn check_replay(&self, idem: &IdempotencyKey) -> Result<(), KeyError> {
        match self.idempotency.lookup(idem).await? {
            IdemState::New => Ok(()),
            IdemState::Mismatch => Err(KeyError::IdempotencyMismatch),
            IdemState::InFlightOrCompleted { resource_id, .. } => {
                let key = resource_id
                    .as_deref()
                    .map(ApiKeyId::from_str)
                    .transpose()
                    .map_err(|e| KeyError::Persistence(e.to_string()))?
                    .ok_or_else(|| {
                        KeyError::Persistence("idempotency record without a key id".to_owned())
                    })?;
                Err(KeyError::SecretAlreadyIssued { key })
            }
        }
    }

    fn render(&self) -> Result<(SecretValue, IssuedSecret), KeyError> {
        render_issued(&self.rng)
    }

    async fn notify_issued(
        &self,
        org: Option<OrgId>,
        team: Option<TeamId>,
        key: ApiKeyId,
        secret: &SecretValue,
    ) {
        let (Some(hook), Some(org), Some(team)) = (&self.issued_hook, org, team) else {
            return;
        };
        hook.issued(&KeyIssue {
            org,
            team,
            key,
            secret,
        })
        .await;
    }

    fn write(&self, actor: &Actor, now: Timestamp) -> KeyWrite {
        KeyWrite {
            audit: audit_entry(actor, EventId::new(self.ids.ulid())),
            event: EventId::new(self.ids.ulid()),
            now,
        }
    }
}

/// The controls a key issued by a key with `caller` controls may carry: none requested inherits the
/// caller's, anything requested must lie inside them.
fn confine(
    caller: &KeyNetwork,
    cidrs: Option<Vec<IpNet>>,
    routes: Option<Vec<String>>,
) -> Result<KeyNetwork, KeyError> {
    let cidrs = match (&caller.cidrs, cidrs) {
        (None, requested) => requested,
        (Some(own), None) => Some(own.clone()),
        (Some(own), Some(requested)) if cidrs_within(&requested, own) => Some(requested),
        (Some(_), Some(_)) => return Err(KeyError::NetworkExceedsCaller),
    };
    let routes = match (&caller.routes, routes) {
        (None, requested) => requested,
        (Some(own), None) => Some(own.clone()),
        (Some(own), Some(requested)) if requested.iter().all(|p| route_pattern_within(p, own)) => {
            Some(requested)
        }
        (Some(_), Some(_)) => return Err(KeyError::NetworkExceedsCaller),
    };
    Ok(KeyNetwork {
        cidrs,
        routes,
        ..KeyNetwork::default()
    })
}

fn gate_error(e: LicenseError) -> KeyError {
    match e {
        LicenseError::LicenseRequired { feature } => KeyError::LicenseRequired { feature },
        other => KeyError::Persistence(other.to_string()),
    }
}

/// A user-owned, project-less, unrestricted-models key of origin `origin` (playground, CLI login).
fn user_key(
    id: ApiKeyId,
    team: TeamId,
    user: UserId,
    name: &str,
    scopes: BTreeSet<KeyScope>,
    expires_at: Timestamp,
    origin: KeyOrigin,
) -> NewKey {
    NewKey {
        id,
        team,
        project: None,
        owner: KeyOwner::User(user),
        name: name.to_owned(),
        scopes,
        allowed_models: Vec::new(),
        allowed_prompts: Vec::new(),
        allowed_search_tools: Vec::new(),
        policies: Vec::new(),
        allowed_tags: Vec::new(),
        default_tags: Vec::new(),
        limit_policy: None,
        expires_at: Some(expires_at),
        rotation_interval: None,
        allowed_cidrs: None,
        allowed_routes: None,
        agent: None,
        allowed_cache_controls: None,
        kind: KeyKind::Standard,
        origin,
    }
}

/// The user a CLI login key may be issued to: the signed-in console user, or the user behind a
/// gateway OAuth access token (the CLI login flow). Keys, the master key and every other external
/// method have none.
fn cli_login_user(caller: &Caller) -> Option<UserId> {
    match caller {
        Caller::Session { user } => Some(*user),
        Caller::External {
            user: Some(user),
            method: AuthMethod::GatewayOAuth { .. },
            ..
        } => Some(*user),
        _ => None,
    }
}

/// The scopes of a CLI login key: always `inference` (no role grant authorizes inference, a key
/// scope does; the caller already passed the own-key write check at `target`), and `admin:read`
/// when asked for and when the user's roles and the asking token both grant admin reads. The roles are judged as the user's (a session), never through the token's
/// scopes, which only limit what the token can hand on.
fn cli_login_scopes(
    actor: &Actor,
    user: UserId,
    target: &Target,
    admin_read: bool,
) -> Result<BTreeSet<KeyScope>, KeyError> {
    let as_user = Subject {
        caller: Caller::Session { user },
        grants: actor.subject.grants.clone(),
    };
    let allows = |action: Action| authorize(&as_user, &action, target) == Decision::Allow;
    let mut scopes = BTreeSet::from([KeyScope::Inference]);
    if admin_read {
        let token_allows = match &actor.subject.caller {
            Caller::External { scopes, .. } => scopes.contains(&KeyScope::AdminRead),
            _ => true,
        };
        if !token_allows || !allows(Action::Read(AdminResource::Keys)) {
            return Err(KeyError::Forbidden);
        }
        scopes.insert(KeyScope::AdminRead);
    }
    Ok(scopes)
}

/// `integration:<agent>:<host>`: the name a CLI login key carries, one live key per user and name.
fn validate_integration_name(name: &str) -> Result<(), KeyError> {
    let invalid = |why: &str| Err(KeyError::Validation(why.to_owned()));
    let mut parts = name.splitn(3, ':');
    let (Some("integration"), Some(agent), Some(host)) = (parts.next(), parts.next(), parts.next())
    else {
        return invalid("the key name must be integration:<agent>:<host>");
    };
    let agent_ok = !agent.is_empty()
        && agent.len() <= 64
        && agent.bytes().all(|b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'_' | b'.')
        });
    let host_ok = !host.is_empty() && host.bytes().all(|b| b.is_ascii_graphic());
    if !agent_ok || !host_ok || name.len() > CLI_LOGIN_NAME_MAX {
        return invalid("the key name must be integration:<agent>:<host>");
    }
    Ok(())
}

fn permit_key(actor: &Actor, action: Action, target: &Target) -> Result<(), KeyError> {
    match authorize(&actor.subject, &action, target) {
        Decision::Allow => Ok(()),
        Decision::Deny(_) => Err(KeyError::Forbidden),
    }
}

/// A missing key, team or ServiceAccount is `NotFound` only to a platform-wide key writer.
fn hide(actor: &Actor, e: KeyError) -> KeyError {
    match e {
        KeyError::NotFound => {
            hide_missing(actor, AdminResource::Keys, TenancyError::NotFound).into()
        }
        other => other,
    }
}

fn owner_user(owner: &KeyOwner) -> Option<UserId> {
    match owner {
        KeyOwner::User(user) => Some(*user),
        KeyOwner::ServiceAccount(..) => None,
    }
}

fn caller_user(actor: &Actor) -> Option<UserId> {
    match actor.subject.caller {
        Caller::Session { user } => Some(user),
        Caller::Key { owner_user, .. } => owner_user,
        Caller::External { user, .. } => user,
        Caller::MasterKey => None,
    }
}

fn grace_until(now: Timestamp, policy: &RotationPolicy) -> Result<Timestamp, KeyError> {
    now.checked_add(policy.grace)
        .map_err(|e| KeyError::Validation(e.to_string()))
}

fn validate_request(req: &KeyRequest, now: Timestamp) -> Result<(), KeyError> {
    let invalid = |why: String| Err(KeyError::Validation(why));
    if req.name.trim().is_empty() {
        return invalid("key name is empty".to_owned());
    }
    if req.expires_at.is_some_and(|at| at <= now) {
        return invalid("`expires_at` is not in the future".to_owned());
    }
    if req.rotation_interval.is_some_and(|d| d.as_secs() == 0) {
        return invalid("`rotation_interval` is shorter than a second".to_owned());
    }
    if req
        .allowed_cidrs
        .iter()
        .flatten()
        .any(|net| !allowlist_entry_valid(net))
    {
        return invalid(
            "an allowlist entry inside the IPv4-mapped block `::ffff:0:0/96` can never match"
                .to_owned(),
        );
    }
    if let Some(bad) = req
        .allowed_routes
        .iter()
        .flatten()
        .find(|route| !route_pattern_valid(route))
    {
        return invalid(format!("route pattern `{bad}` matches no route"));
    }
    if let Some(bad) = req
        .allowed_cache_controls
        .iter()
        .flatten()
        .find(|name| !is_cache_control_name(name))
    {
        return invalid(format!("`{bad}` is not a cache control"));
    }
    for tag in req.allowed_tags.iter().chain(&req.default_tags) {
        validate_tag_name(tag).map_err(|e| KeyError::Validation(e.to_string()))?;
    }
    if req.allowed_prompts.len() > MAX_BOUND_PROMPTS
        || req
            .allowed_prompts
            .iter()
            .any(|name| !valid_prompt_name(name))
    {
        return invalid("`allowed_prompts` holds too many or invalid prompt names".to_owned());
    }
    if req.allowed_search_tools.len() > MAX_ALLOWED_SEARCH_TOOLS
        || req
            .allowed_search_tools
            .iter()
            .any(|name| !valid_search_tool_name(name))
    {
        return invalid(
            "`allowed_search_tools` holds too many or invalid search tool names".to_owned(),
        );
    }
    if req.policies.len() > MAX_BOUND_POLICIES
        || req.policies.iter().any(|name| !valid_policy_name(name))
    {
        return invalid("`policies` holds too many or invalid policy names".to_owned());
    }
    req.limit_policy
        .as_ref()
        .map(LimitPolicy::validate)
        .transpose()
        .map(|_| ())
        .map_err(|e| KeyError::Validation(e.to_string()))
}

/// The record key of `actor`'s write: `user:<ulid>` or `key:<ulid>` and the request digest.
fn idempotency_key(
    actor: &Actor,
    op: &str,
    target: Option<ApiKeyId>,
    key: &str,
    request: &serde_json::Value,
) -> Result<IdempotencyKey, KeyError> {
    let key = resolve(RequiredPolicy::Required, Some(key))
        .map_err(|e| KeyError::Validation(e.to_string()))?
        .ok_or_else(|| KeyError::Validation("`Idempotency-Key` is required".to_owned()))?;
    let target = target.map(|t| t.to_string());
    Ok(IdempotencyKey {
        principal_id: principal_id(actor),
        key,
        request_sha256: request_digest(op, target.as_deref(), request),
    })
}

impl<R, I, T, S, C, G, L> GatedConfigSource for Keys<R, I, T, S, C, G, L>
where
    R: KeyRepo,
    I: IdempotencyRepo,
    T: TenancyRepo,
    S: SecretRng,
    C: Clock,
    G: IdGen + 'static,
    L: LicenseRepo + 'static,
{
    /// Keys whose allowlist or route ACL needs a feature the license does not grant.
    async fn gated_configs(
        &self,
        org: Option<OrgId>,
    ) -> Result<Vec<GatedConfigEntry>, LicenseError> {
        let cidrs = self.gate.is_unlicensed(FeatureId::ScopedIpAllowlist);
        let routes = self.gate.is_unlicensed(FeatureId::KeyRouteAcl);
        if !cidrs && !routes {
            return Ok(Vec::new());
        }
        let uses = self
            .repo
            .gated_networks(org)
            .await
            .map_err(|e| LicenseError::Persistence(e.to_string()))?;
        Ok(uses
            .iter()
            .flat_map(|u| {
                [
                    (u.cidrs && cidrs)
                        .then(|| entry(u, FeatureId::ScopedIpAllowlist, "key IP allowlist")),
                    (u.routes && routes).then(|| entry(u, FeatureId::KeyRouteAcl, "key route ACL")),
                ]
            })
            .flatten()
            .collect())
    }
}

fn entry(u: &KeyNetworkUse, feature: FeatureId, summary: &str) -> GatedConfigEntry {
    GatedConfigEntry {
        feature,
        owner_org: Some(u.org),
        object_kind: "api_key",
        object_id: u.key.to_string(),
        summary: summary.to_owned(),
    }
}

/// A fresh `sk-<prefix8>-<secret32>` and its persisted form.
pub fn render_issued(rng: &impl SecretRng) -> Result<(SecretValue, IssuedSecret), KeyError> {
    for _ in 0..RENDER_ATTEMPTS {
        let mut prefix = Zeroizing::new([0u8; PREFIX_BYTES]);
        let mut secret = Zeroizing::new([0u8; SECRET_BYTES]);
        rng.fill(prefix.as_mut_slice());
        rng.fill(secret.as_mut_slice());
        match render_key(prefix.as_slice(), secret.as_slice()) {
            Ok((key, prefix)) => {
                let parsed =
                    parse_key(key.expose()).map_err(|e| KeyError::Persistence(e.to_string()))?;
                let s = IssuedSecret {
                    hash: parsed.hash,
                    prefix,
                };
                return Ok((key, s));
            }
            Err(KeyFormatError::NotEnoughEntropy) => continue,
            Err(e @ KeyFormatError::WrongShape) => {
                return Err(KeyError::Persistence(e.to_string()));
            }
        }
    }
    Err(KeyError::Persistence(
        KeyFormatError::NotEnoughEntropy.to_string(),
    ))
}

/// What the HTTP layer needs from key management (design §8.11.3; plan P10 Task 13).
pub trait KeyFlows: Send + Sync + 'static {
    fn create(
        &self,
        actor: &Actor,
        req: KeyRequest,
        idem_key: &str,
        request: &serde_json::Value,
    ) -> impl std::future::Future<Output = Result<Issued, KeyError>> + Send;

    fn create_agent(
        &self,
        actor: &Actor,
        agent: AgentId,
        req: KeyRequest,
        idem_key: &str,
        request: &serde_json::Value,
    ) -> impl std::future::Future<Output = Result<Issued, KeyError>> + Send;

    fn rotate(
        &self,
        actor: &Actor,
        key: ApiKeyId,
        idem_key: &str,
        request: &serde_json::Value,
    ) -> impl std::future::Future<Output = Result<Issued, KeyError>> + Send;

    fn claim(
        &self,
        actor: &Actor,
        key: ApiKeyId,
        idem_key: &str,
        request: &serde_json::Value,
    ) -> impl std::future::Future<Output = Result<Issued, KeyError>> + Send;

    fn revoke(
        &self,
        actor: &Actor,
        key: ApiKeyId,
    ) -> impl std::future::Future<Output = Result<(), KeyError>> + Send;

    fn block(
        &self,
        actor: &Actor,
        key: ApiKeyId,
    ) -> impl std::future::Future<Output = Result<(), KeyError>> + Send;

    fn unblock(
        &self,
        actor: &Actor,
        key: ApiKeyId,
    ) -> impl std::future::Future<Output = Result<(), KeyError>> + Send;
}

impl<R, I, T, S, C, G, L> KeyFlows for Keys<R, I, T, S, C, G, L>
where
    R: KeyRepo + 'static,
    I: IdempotencyRepo + 'static,
    T: TenancyRepo + 'static,
    S: SecretRng + 'static,
    C: Clock + 'static,
    G: IdGen + 'static,
    L: LicenseRepo + 'static,
{
    async fn create(
        &self,
        actor: &Actor,
        req: KeyRequest,
        idem_key: &str,
        request: &serde_json::Value,
    ) -> Result<Issued, KeyError> {
        Keys::create(self, actor, req, idem_key, request).await
    }

    async fn create_agent(
        &self,
        actor: &Actor,
        agent: AgentId,
        req: KeyRequest,
        idem_key: &str,
        request: &serde_json::Value,
    ) -> Result<Issued, KeyError> {
        Keys::create_agent(self, actor, agent, req, idem_key, request).await
    }

    async fn rotate(
        &self,
        actor: &Actor,
        key: ApiKeyId,
        idem_key: &str,
        request: &serde_json::Value,
    ) -> Result<Issued, KeyError> {
        Keys::rotate(self, actor, key, idem_key, request).await
    }

    async fn claim(
        &self,
        actor: &Actor,
        key: ApiKeyId,
        idem_key: &str,
        request: &serde_json::Value,
    ) -> Result<Issued, KeyError> {
        Keys::claim(self, actor, key, idem_key, request).await
    }

    async fn revoke(&self, actor: &Actor, key: ApiKeyId) -> Result<(), KeyError> {
        Keys::revoke(self, actor, key).await
    }

    async fn block(&self, actor: &Actor, key: ApiKeyId) -> Result<(), KeyError> {
        Keys::block(self, actor, key).await
    }

    async fn unblock(&self, actor: &Actor, key: ApiKeyId) -> Result<(), KeyError> {
        Keys::unblock(self, actor, key).await
    }
}
