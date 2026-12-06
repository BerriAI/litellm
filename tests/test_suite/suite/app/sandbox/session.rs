//! Harness sessions (plan P9 Task 21, design §8.23.6) on real PostgreSQL: the callback key issued
//! with a session, who may see a session, and how sessions end. The runner is a typed stand-in
//! (D2 exception) that records the key it is given and can be told to fail; everything else runs
//! for real.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use litellm_app::sandbox::{
    BillingScope, CreateSession, HarnessReaper, HarnessSessionSource, RegisterProfile,
    SandboxBillingError, SandboxProfileService, SandboxTerms, SessionBilling, SessionCaller,
    SessionConfig, SessionEnd, SessionError, SessionParts, SessionService, TurnReport,
    TurnSettlement,
};
use litellm_app::{OsSecretRng, SystemClock, UlidGen};
use litellm_domain::admission::scopes::{AllowedModels, EntityFacts, PrincipalFacts};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{
    ApiKeyId, CatalogVersionId, HarnessSessionId, OperationId, OrgId, SandboxProfileId, TeamId,
    UserId,
};
use litellm_domain::limits::{LimitScope, ScopeKind};
use litellm_domain::sandbox::harness::{Harness, Permission, SessionRequest};
use litellm_domain::sandbox::harness_wire::{HarnessEventWire, HarnessSessionReply};
use litellm_domain::sandbox::profile::{
    Backend, EgressPolicy, ImageDigest, SandboxPrice, SandboxProfile,
};
use litellm_domain::sandbox::session::HarnessSessionState;
use litellm_domain::sandbox::session::SessionEvent;
use litellm_infra_postgres::harness_sessions::PgHarnessSessionRepo;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::sandbox_profiles::PgSandboxProfileRepo;
use litellm_ports::keys::{IssuedSecret, KeyWrite, NewKey};
use litellm_ports::platform::{
    DueSession, HarnessRepoError, HarnessSessionRepo, NewHarnessSession, ParentGrants,
    SessionBillingState, StoredHarnessSession,
};
use litellm_ports::sandbox::{
    HarnessCreate, HarnessEventStream, HarnessRunner, HarnessTurnRequest, RunnerError,
};
use litellm_ports::telemetry::ScrapeSource;
use litellm_ports::tenancy::Actor;
use litellm_ports::tenancy::AuditEntry;
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use ulid::Ulid;

use crate::server::p3_wiring::test_key;
use crate::support::bounded;

#[derive(Default)]
pub(super) struct FakeRunner {
    down: AtomicBool,
    keys: Mutex<Vec<String>>,
    deleted: Mutex<Vec<HarnessSessionId>>,
    created: Mutex<Vec<HarnessCreate>>,
    pub(super) script: Mutex<Option<Script>>,
    pub(super) interrupts: Mutex<Vec<Ulid>>,
    pub(super) stream_dropped: Arc<AtomicBool>,
    pub(super) alive_state: Mutex<Option<String>>,
    pub(super) approvals: Mutex<Vec<(String, bool)>>,
    pub(super) files: Mutex<Vec<String>>,
    pub(super) turn_refusal: Mutex<Option<String>>,
}

/// What the next turn on the runner does: the events it emits, then it ends or stays silent.
pub(super) struct Script {
    pub(super) events: Vec<HarnessEventWire>,
    pub(super) hang: bool,
}

struct DropFlag(Arc<AtomicBool>);

impl Drop for DropFlag {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

#[derive(Clone)]
pub(super) struct Runner(pub(super) Arc<FakeRunner>);

impl HarnessRunner for Runner {
    async fn create_session(
        &self,
        request: &HarnessCreate,
    ) -> Result<HarnessSessionReply, RunnerError> {
        if self.0.down.load(Ordering::SeqCst) {
            return Err(RunnerError::Unavailable);
        }
        self.0
            .keys
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(request.callback_token.expose().to_owned());
        self.0
            .created
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(request.clone());
        Ok(HarnessSessionReply {
            session_id: format!("runner-{}", request.session_id),
            state: "ready".to_owned(),
            harness: request.harness.as_str().to_owned(),
            model: request.model.clone(),
            native_session_id: None,
            turns: 0,
        })
    }

    async fn get_session(
        &self,
        _org: OrgId,
        session: Ulid,
    ) -> Result<HarnessSessionReply, RunnerError> {
        let state = self
            .0
            .alive_state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
            .ok_or(RunnerError::Unavailable)?;
        Ok(HarnessSessionReply {
            session_id: session.to_string(),
            state,
            harness: "claude_code".to_owned(),
            model: "claude".to_owned(),
            native_session_id: None,
            turns: 0,
        })
    }

    async fn run_turn(
        &self,
        _request: &HarnessTurnRequest,
    ) -> Result<HarnessEventStream, RunnerError> {
        if let Some(code) = self
            .0
            .turn_refusal
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
        {
            return Err(RunnerError::Rejected(code));
        }
        let script = self
            .0
            .script
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .ok_or(RunnerError::Unavailable)?;
        let state = (
            std::collections::VecDeque::from(script.events),
            script.hang,
            DropFlag(Arc::clone(&self.0.stream_dropped)),
        );
        Ok(Box::pin(futures_util::stream::unfold(
            state,
            |(mut queue, hang, flag)| async move {
                match queue.pop_front() {
                    Some(event) => Some((Ok(event), (queue, hang, flag))),
                    None if hang => std::future::pending().await,
                    None => None,
                }
            },
        )))
    }

    async fn answer_approval(
        &self,
        _org: OrgId,
        _session: Ulid,
        approval_id: &str,
        allow: bool,
        _reason: Option<String>,
    ) -> Result<(), RunnerError> {
        self.0
            .approvals
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((approval_id.to_owned(), allow));
        Ok(())
    }

    async fn interrupt(&self, _org: OrgId, session: Ulid) -> Result<(), RunnerError> {
        self.0
            .interrupts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(session);
        Ok(())
    }

    async fn delete_session(&self, _org: OrgId, session: Ulid) -> Result<(), RunnerError> {
        self.0
            .deleted
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(HarnessSessionId::new(session));
        Ok(())
    }

    async fn read_file(
        &self,
        _org: OrgId,
        _session: Ulid,
        path: &str,
    ) -> Result<Vec<u8>, RunnerError> {
        self.0
            .files
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(path.to_owned());
        Ok(path.as_bytes().to_vec())
    }
}

#[derive(Default)]
pub(super) struct FakeBilling {
    reserved: Mutex<Vec<HarnessSessionId>>,
    reserved_seconds: Mutex<Vec<u32>>,
    released: Mutex<Vec<HarnessSessionId>>,
    ended: Mutex<Vec<(HarnessSessionId, SessionEnd)>>,
    turn: Mutex<Option<TurnSettlement>>,
    pub(super) reports: Mutex<Vec<TurnReport>>,
    fail_end: AtomicBool,
    fail_for: Mutex<Vec<HarnessSessionId>>,
}

#[derive(Clone)]
pub(super) struct Billing(pub(super) Arc<FakeBilling>);

impl SessionBilling for Billing {
    async fn reserve(
        &self,
        _scope: &BillingScope,
        terms: &SandboxTerms,
        session: HarnessSessionId,
    ) -> Result<SessionBillingState, SandboxBillingError> {
        self.0
            .reserved_seconds
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(terms.max_session_seconds);
        self.0
            .reserved
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(session);
        Ok(SessionBillingState {
            priced_at: None,
            op: OperationId::new(Ulid::new()),
            event_at: jiff::Timestamp::now(),
            price_version: PriceVersion {
                catalog: CatalogVersionId::new(Ulid::new()),
                overrides: OverridesRevision(0),
            },
        })
    }

    async fn release(
        &self,
        _terms: &SandboxTerms,
        session: HarnessSessionId,
        _state: &SessionBillingState,
    ) -> Result<(), SandboxBillingError> {
        self.0
            .released
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(session);
        Ok(())
    }

    async fn settle_turn(
        &self,
        _scope: &BillingScope,
        _terms: &SandboxTerms,
        _session: &StoredHarnessSession,
        report: &TurnReport,
    ) -> Result<TurnSettlement, SandboxBillingError> {
        self.0
            .reports
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(report.clone());
        Ok(self
            .0
            .turn
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .unwrap_or(TurnSettlement::Duplicate))
    }

    async fn settle_end(
        &self,
        _terms: &SandboxTerms,
        session: &StoredHarnessSession,
        end: SessionEnd,
    ) -> Result<(), SandboxBillingError> {
        let failing = self
            .0
            .fail_for
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .contains(&session.id);
        if failing || self.0.fail_end.load(Ordering::SeqCst) {
            return Err(SandboxBillingError::Unavailable);
        }
        self.0
            .ended
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((session.id, end));
        Ok(())
    }

    async fn renew(&self, _live: &[(HarnessSessionId, OperationId)]) -> usize {
        0
    }
}

pub(super) type Svc = SessionService<
    PgHarnessSessionRepo,
    PgSandboxProfileRepo,
    Runner,
    UlidGen,
    SystemClock,
    OsSecretRng,
    Billing,
>;

pub(super) struct Env {
    _db: TestDb,
    pub(super) pool: PgPool,
    pub(super) pools: PgPools,
    pub(super) svc: Svc,
    pub(super) runner: Arc<FakeRunner>,
    pub(super) billing: Arc<FakeBilling>,
    pub(super) ids: FixtureIds,
    pub(super) profile: SandboxProfileId,
    pub(super) caller: SessionCaller,
}

fn profile_value() -> SandboxProfile {
    SandboxProfile {
        backend: Backend::Kubernetes,
        image: Some(ImageDigest::parse(&format!("sha256:{}", "ab".repeat(32))).unwrap()),
        cpu: None,
        memory_mib: None,
        disk_mib: None,
        pids: None,
        max_session_seconds: 3600,
        max_turn_seconds: 600,
        egress: EgressPolicy::DenyAllExceptGateway,
        allowed_harnesses: BTreeSet::from([Harness::ClaudeCode, Harness::ToolLoop]),
        price: SandboxPrice {
            per_second: rust_decimal::Decimal::ZERO,
            per_session: rust_decimal::Decimal::ZERO,
        },
    }
}

pub(super) fn session_config() -> SessionConfig {
    SessionConfig::new(url::Url::parse("https://gateway.test/harness/v1").unwrap())
}

pub(super) fn session_service(
    pools: &PgPools,
    runner: &Arc<FakeRunner>,
    billing: &Arc<FakeBilling>,
    cfg: SessionConfig,
) -> Svc {
    SessionService::new(
        SessionParts {
            sessions: PgHarnessSessionRepo::new(pools),
            profiles: PgSandboxProfileRepo::new(pools),
            runner: Runner(Arc::clone(runner)),
            ids: UlidGen,
            clock: SystemClock,
            rng: OsSecretRng,
            billing: Billing(Arc::clone(billing)),
        },
        cfg,
    )
}

pub(super) fn caller_facts(ids: &FixtureIds) -> PrincipalFacts {
    let entity = |kind: ScopeKind, id: Ulid| EntityFacts {
        scope: LimitScope::owner(kind, id.to_string()),
        policy: None,
        policy_version: 1,
        blocked: false,
        expired: false,
        allowed_models: AllowedModels::Inherit,
    };
    PrincipalFacts {
        key: Some(entity(ScopeKind::Key, ids.key)),
        project: None,
        team: entity(ScopeKind::Team, ids.team),
        membership: None,
        org: entity(ScopeKind::Org, ids.org),
        end_user: None,
        tags: Vec::new(),
    }
}

pub(super) fn caller_of(ids: &FixtureIds, key: Ulid, team_admin: bool) -> SessionCaller {
    SessionCaller {
        org: OrgId::new(ids.org),
        team: TeamId::new(ids.team),
        project: None,
        user: Some(UserId::new(ids.user)),
        key: Some(ApiKeyId::new(key)),
        service_account: None,
        identity: format!("user:{}", UserId::new(ids.user)),
        grants: if team_admin {
            vec![RoleGrant {
                role: Role::TeamAdmin,
                scope: RoleScope::Team(TeamId::new(ids.team)),
            }]
        } else {
            Vec::new()
        },
        membership: None,
        facts: caller_facts(ids),
    }
}

pub(super) async fn env(case: &str, cfg: SessionConfig) -> Env {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-harness-sessions".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let ids = TenantFixture::insert_org_team_key_with_secret(&pool, &test_key())
        .await
        .unwrap();
    let platform = Actor {
        subject: Subject {
            caller: Caller::Session {
                user: UserId::new(ids.user),
            },
            grants: vec![RoleGrant {
                role: Role::PlatformAdmin,
                scope: RoleScope::Platform,
            }],
        },
        audit_id: "test".to_owned(),
    };
    let profiles = SandboxProfileService::new(
        PgSandboxProfileRepo::new(&pools),
        UlidGen,
        litellm_app::sandbox::session::DEFAULT_SESSION_TTL,
    );
    let profile = profiles
        .register(
            &platform,
            RegisterProfile {
                owner_org: None,
                name: "default".to_owned(),
                profile: profile_value(),
            },
        )
        .await
        .unwrap()
        .id;
    profiles
        .grant(
            &platform,
            profile,
            litellm_app::sandbox::Grantee::Org(OrgId::new(ids.org)),
        )
        .await
        .unwrap();
    let runner = Arc::new(FakeRunner::default());
    let billing = Arc::new(FakeBilling::default());
    let svc = session_service(&pools, &runner, &billing, cfg);
    let caller = caller_of(&ids, ids.key, false);
    Env {
        _db: db,
        pool,
        pools,
        svc,
        runner,
        billing,
        ids,
        profile,
        caller,
    }
}

impl Env {
    pub(super) async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    pub(super) fn request(&self, harness: Harness, models: &[&str]) -> CreateSession {
        CreateSession {
            request: SessionRequest {
                harness,
                permissions: Permission::Full,
                max_turns: None,
                timeout_seconds: None,
                structured_output: false,
                custom_tools: false,
                skills: false,
                disable_tools: false,
                resume: false,
            },
            profile: self.profile,
            models: if models.is_empty() {
                vec!["claude".to_owned()]
            } else {
                models.iter().map(|m| (*m).to_owned()).collect()
            },
            model_group: None,
        }
    }

    async fn key_row(&self, key: ApiKeyId) -> KeyRow {
        let row = sqlx::query!(
            "SELECT state, kind, scopes, allowed_models, allowed_routes, default_tags,
                    (expires_at IS NOT NULL) AS \"has_expiry!\", key_hash IS NOT NULL AS \"has_hash!\"
               FROM api_keys WHERE id = $1",
            to_uuid(key.ulid())
        )
        .fetch_one(&self.pool)
        .await
        .unwrap();
        KeyRow {
            state: row.state,
            kind: row.kind,
            scopes: row.scopes,
            models: row.allowed_models,
            routes: row.allowed_routes,
            tags: row.default_tags,
            has_expiry: row.has_expiry,
            has_hash: row.has_hash,
        }
    }

    async fn set_parent_models(&self, models: &[&str]) {
        let models: Vec<String> = models.iter().map(|m| (*m).to_owned()).collect();
        sqlx::query!(
            "UPDATE api_keys SET allowed_models = $2 WHERE id = $1",
            to_uuid(self.ids.key),
            &models
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }

    pub(super) async fn backdate(&self, session: HarnessSessionId, expires: &str, heartbeat: &str) {
        sqlx::query!(
            "UPDATE harness_sessions
                SET expires_at = now() + ($2::text)::interval,
                    heartbeat_at = now() + ($3::text)::interval
              WHERE id = $1",
            to_uuid(session.ulid()),
            expires,
            heartbeat
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }
}

struct KeyRow {
    state: String,
    kind: String,
    scopes: Vec<String>,
    models: Vec<String>,
    routes: Option<Vec<String>>,
    tags: Vec<String>,
    has_expiry: bool,
    has_hash: bool,
}

#[tokio::test]
async fn the_session_key_is_inference_only_route_limited_and_narrowed_to_the_declared_models() {
    bounded(async {
        let env = env("harness_key_scope", session_config()).await;
        env.set_parent_models(&["gpt-4o", "claude"]).await;
        let session = env
            .svc
            .create(
                &env.caller,
                env.request(Harness::ClaudeCode, &["claude", "other"]),
            )
            .await
            .unwrap();
        let key = env.key_row(session.session_key.unwrap()).await;
        assert_eq!(key.kind, "sandbox_session");
        assert_eq!(key.state, "active");
        assert_eq!(key.scopes, vec!["inference".to_owned()]);
        assert_eq!(key.models, vec!["claude".to_owned()]);
        assert_eq!(key.routes, Some(vec!["/harness/v1/*".to_owned()]));
        assert_eq!(
            key.tags,
            vec!["harness".to_owned(), "claude_code".to_owned()]
        );
        assert!(key.has_expiry && key.has_hash);
        assert_eq!(session.status, HarnessSessionState::Ready);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn declared_models_the_parent_does_not_allow_are_refused_not_widened() {
    bounded(async {
        let env = env("harness_models_refused", session_config()).await;
        env.set_parent_models(&["gpt-4o"]).await;
        let refused = env
            .svc
            .create(&env.caller, env.request(Harness::ClaudeCode, &["claude"]))
            .await
            .unwrap_err();
        assert!(matches!(refused, SessionError::Invalid(_)), "{refused:?}");
        assert!(env.runner.keys.lock().unwrap().is_empty());
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_key_plaintext_reaches_the_runner_and_is_never_stored() {
    bounded(async {
        let env = env("harness_plaintext", session_config()).await;
        let session = env
            .svc
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();
        let plaintext = env.runner.keys.lock().unwrap()[0].clone();
        assert!(plaintext.starts_with("sk-"));
        let shown = format!("{session:?}");
        assert!(!shown.contains(&plaintext));
        let stored = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM (
                 SELECT row_to_json(a)::text AS t FROM api_keys a
                 UNION ALL SELECT row_to_json(h)::text FROM harness_sessions h
                 UNION ALL SELECT row_to_json(o)::text FROM event_outbox o
                 UNION ALL SELECT row_to_json(l)::text FROM audit_log l) x
               WHERE position($1 in x.t) > 0"#,
            plaintext
        )
        .fetch_one(&env.pool)
        .await
        .unwrap();
        assert_eq!(stored, 0);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_runner_that_is_down_fails_the_create_and_leaves_no_key_or_session() {
    bounded(async {
        let env = env("harness_runner_down", session_config()).await;
        env.runner.down.store(true, Ordering::SeqCst);
        let refused = env
            .svc
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap_err();
        assert_eq!(refused, SessionError::SandboxUnavailable);
        let keys = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM api_keys WHERE kind = 'sandbox_session'"#
        )
        .fetch_one(&env.pool)
        .await
        .unwrap();
        let sessions = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM harness_sessions"#)
            .fetch_one(&env.pool)
            .await
            .unwrap();
        assert_eq!((keys, sessions), (0, 0));
        assert_eq!(
            *env.billing.reserved.lock().unwrap(),
            *env.billing.released.lock().unwrap(),
            "a reservation taken for a session the runner refused is given back"
        );
        assert_eq!(env.billing.reserved.lock().unwrap().len(), 1);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_harness_the_profile_or_key_does_not_allow_is_forbidden() {
    bounded(async {
        let env = env("harness_not_allowed", session_config()).await;
        let outside_profile = env
            .svc
            .create(&env.caller, env.request(Harness::Codex, &[]))
            .await
            .unwrap_err();
        assert_eq!(outside_profile, SessionError::Forbidden);
        sqlx::query!(
            "UPDATE api_keys SET allowed_harnesses = '{tool_loop}' WHERE id = $1",
            to_uuid(env.ids.key)
        )
        .execute(&env.pool)
        .await
        .unwrap();
        let outside_key = env
            .svc
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap_err();
        assert_eq!(outside_key, SessionError::Forbidden);
        env.svc
            .create(&env.caller, env.request(Harness::ToolLoop, &[]))
            .await
            .unwrap();
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_profile_the_org_was_not_granted_does_not_exist_for_it() {
    bounded(async {
        let env = env("harness_profile_not_granted", session_config()).await;
        let mut request = env.request(Harness::ClaudeCode, &[]);
        request.profile = SandboxProfileId::new(Ulid::new());
        let refused = env.svc.create(&env.caller, request).await.unwrap_err();
        assert_eq!(refused, SessionError::NotFound);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn only_the_creator_and_a_team_admin_see_a_session_and_others_get_not_found() {
    bounded(async {
        let env = env("harness_visibility", session_config()).await;
        let session = env
            .svc
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();
        let mut stranger = env.caller.clone();
        let someone = UserId::new(Ulid::new());
        stranger.user = Some(someone);
        stranger.identity = format!("user:{someone}");
        assert_eq!(
            env.svc.get(&stranger, session.id).await.unwrap_err(),
            SessionError::NotFound
        );
        assert_eq!(
            env.svc.delete(&stranger, session.id).await.unwrap_err(),
            SessionError::NotFound
        );
        assert!(env.svc.list(&stranger).await.unwrap().is_empty());
        let mut admin = stranger.clone();
        admin.grants = vec![RoleGrant {
            role: Role::TeamAdmin,
            scope: RoleScope::Team(admin.team),
        }];
        assert_eq!(
            env.svc.get(&admin, session.id).await.unwrap().id,
            session.id
        );
        let mut foreign = admin.clone();
        foreign.team = TeamId::new(Ulid::new());
        assert_eq!(
            env.svc.get(&foreign, session.id).await.unwrap_err(),
            SessionError::NotFound
        );
        // The §8.15 rule: an administrator of the organization and of the platform also reads it.
        for grant in [
            RoleGrant {
                role: Role::OrgAdmin,
                scope: RoleScope::Org(stranger.org),
            },
            RoleGrant {
                role: Role::PlatformAdmin,
                scope: RoleScope::Platform,
            },
        ] {
            let mut lead = stranger.clone();
            lead.grants = vec![grant];
            assert_eq!(env.svc.get(&lead, session.id).await.unwrap().id, session.id);
        }
        let mut other_org_admin = stranger.clone();
        other_org_admin.grants = vec![RoleGrant {
            role: Role::OrgAdmin,
            scope: RoleScope::Org(OrgId::new(Ulid::new())),
        }];
        assert_eq!(
            env.svc.get(&other_org_admin, session.id).await.unwrap_err(),
            SessionError::NotFound
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn closing_a_session_revokes_its_key_in_the_same_step_and_is_idempotent() {
    bounded(async {
        let env = env("harness_close", session_config()).await;
        let session = env
            .svc
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();
        env.svc.delete(&env.caller, session.id).await.unwrap();
        env.svc.delete(&env.caller, session.id).await.unwrap();
        let ended = env.svc.get(&env.caller, session.id).await.unwrap();
        assert_eq!(ended.status, HarnessSessionState::Terminated);
        assert_eq!(
            env.key_row(session.session_key.unwrap()).await.state,
            "revoked"
        );
        assert_eq!(env.runner.deleted.lock().unwrap().len(), 1);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn revoking_the_parent_key_ends_its_sessions_and_their_keys() {
    bounded(async {
        let env = env("harness_parent_revoked", session_config()).await;
        let first = env
            .svc
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();
        let second = env
            .svc
            .create(&env.caller, env.request(Harness::ToolLoop, &[]))
            .await
            .unwrap();
        let ended = env
            .svc
            .end_for_parent(ApiKeyId::new(env.ids.key))
            .await
            .unwrap();
        assert_eq!(ended, 2);
        for session in [first, second] {
            let stored = env.svc.get(&env.caller, session.id).await.unwrap();
            assert_eq!(stored.status, HarnessSessionState::Terminated);
            assert_eq!(
                env.key_row(session.session_key.unwrap()).await.state,
                "revoked"
            );
        }
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn interrupting_an_idle_session_is_a_noop() {
    bounded(async {
        let env = env("harness_interrupt_idle", session_config()).await;
        let session = env
            .svc
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();
        let after = env.svc.interrupt(&env.caller, session.id).await.unwrap();
        assert_eq!(after.status, HarnessSessionState::Ready);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_silent_runner_marks_the_session_lost_and_an_overdue_one_expired() {
    bounded(async {
        let env = env("harness_reaper", session_config()).await;
        let silent = env
            .svc
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();
        let overdue = env
            .svc
            .create(&env.caller, env.request(Harness::ToolLoop, &[]))
            .await
            .unwrap();
        let healthy = env
            .svc
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();
        env.backdate(silent.id, "1 hour", "-5 minutes").await;
        env.backdate(overdue.id, "-1 minute", "0 seconds").await;
        let reaper = HarnessReaper {
            service: Arc::new(session_service(
                &env.pools,
                &env.runner,
                &env.billing,
                session_config(),
            )),
        };
        let other = HarnessReaper {
            service: Arc::new(session_service(
                &env.pools,
                &env.runner,
                &env.billing,
                session_config(),
            )),
        };
        let (a, b) = tokio::join!(reaper.service.reap(), other.service.reap());
        assert_eq!(a.unwrap() + b.unwrap(), 2);
        let status = |id| env.svc.get(&env.caller, id);
        assert_eq!(
            status(silent.id).await.unwrap().status,
            HarnessSessionState::Lost
        );
        assert_eq!(
            status(overdue.id).await.unwrap().status,
            HarnessSessionState::Expired
        );
        assert_eq!(
            status(healthy.id).await.unwrap().status,
            HarnessSessionState::Ready
        );
        let ended = env.billing.ended.lock().unwrap().clone();
        assert!(
            [
                (silent.id, SessionEnd::Lost),
                (overdue.id, SessionEnd::Expired)
            ]
            .iter()
            .all(|entry| ended.contains(entry)),
            "each reaped session is settled by how it ended: {ended:?}"
        );
        assert_eq!(
            env.key_row(silent.session_key.unwrap()).await.state,
            "revoked"
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_expired_session_cannot_be_resumed() {
    bounded(async {
        let env = env("harness_resume", session_config()).await;
        let session = env
            .svc
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();
        env.svc.resume_check(&env.caller, session.id).await.unwrap();
        env.backdate(session.id, "-1 minute", "0 seconds").await;
        assert_eq!(
            env.svc
                .resume_check(&env.caller, session.id)
                .await
                .unwrap_err(),
            SessionError::SessionStateLost
        );
        env.close().await;
    })
    .await;
}

fn report(turn: u32, seconds: u64) -> TurnReport {
    TurnReport {
        turn,
        seconds,
        runner_instance: "runner".to_owned(),
        interrupted: false,
    }
}

fn armed() -> SessionBillingState {
    SessionBillingState {
        priced_at: None,
        op: OperationId::new(Ulid::new()),
        event_at: jiff::Timestamp::now(),
        price_version: PriceVersion {
            catalog: CatalogVersionId::new(Ulid::new()),
            overrides: OverridesRevision(0),
        },
    }
}

#[tokio::test]
async fn second_turn_while_one_is_running_is_refused() {
    bounded(async {
        let env = env("harness_second_turn", session_config()).await;
        let session = env
            .svc
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();
        let running = env.svc.begin_turn(&env.caller, session.id, None).await.unwrap();
        assert_eq!(running.status, HarnessSessionState::Running);
        assert!(running.turn_started_at.is_some());
        let second = env
            .svc
            .begin_turn(&env.caller, session.id, None)
            .await
            .unwrap_err();
        assert_eq!(second, SessionError::TurnInProgress);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_settled_turn_moves_the_billing_cursor_and_returns_the_session_to_idle() {
    bounded(async {
        let env = env("harness_turn_cursor", session_config()).await;
        let session = env
            .svc
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();
        env.svc.begin_turn(&env.caller, session.id, None).await.unwrap();
        let next = armed();
        *env.billing.turn.lock().unwrap() = Some(TurnSettlement::Settled {
            charged_seconds: 7,
            clamped: false,
            next: Some(next),
            budget_exhausted: false,
        });
        let after = env
            .svc
            .end_turn(&env.caller, session.id, &report(0, 7))
            .await
            .unwrap();
        assert_eq!(after.status, HarnessSessionState::Idle);
        assert_eq!((after.billed_turns, after.billed_seconds), (1, 7));
        assert_eq!(after.billing.map(|state| state.op), Some(next.op));
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_turn_after_which_nothing_is_reserved_ends_the_session_and_revokes_its_key() {
    bounded(async {
        let env = env("harness_turn_exhausted", session_config()).await;
        let session = env
            .svc
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();
        env.svc.begin_turn(&env.caller, session.id, None).await.unwrap();
        *env.billing.turn.lock().unwrap() = Some(TurnSettlement::Settled {
            charged_seconds: 3600,
            clamped: false,
            next: None,
            budget_exhausted: true,
        });
        let after = env
            .svc
            .end_turn(&env.caller, session.id, &report(0, 3600))
            .await
            .unwrap();
        assert_eq!(after.status, HarnessSessionState::Terminated);
        assert_eq!(
            env.key_row(session.session_key.unwrap()).await.state,
            "revoked"
        );
        let refused = env
            .svc
            .begin_turn(&env.caller, session.id, None)
            .await
            .unwrap_err();
        assert_eq!(refused, SessionError::NoTurnBudget);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn only_the_owner_can_report_a_turn() {
    bounded(async {
        let env = env("harness_turn_owner", session_config()).await;
        let session = env
            .svc
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();
        let admin = SessionCaller {
            identity: "user:someone-else".to_owned(),
            ..caller_of(&env.ids, env.ids.key, true)
        };
        let refused = env
            .svc
            .end_turn(&admin, session.id, &report(0, 5))
            .await
            .unwrap_err();
        assert_eq!(refused, SessionError::Forbidden);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn revoking_the_parent_revokes_the_session_key_even_when_settlement_fails() {
    bounded(async {
        let env = env("harness_revoke_settlement_fails", session_config()).await;
        let session = env
            .svc
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();
        env.billing.fail_end.store(true, Ordering::SeqCst);
        let ended = env
            .svc
            .end_for_parent(ApiKeyId::new(env.ids.key))
            .await
            .unwrap();
        assert_eq!(ended, 1);
        assert_eq!(
            env.key_row(session.session_key.unwrap()).await.state,
            "revoked"
        );
        let stored = env.svc.get(&env.caller, session.id).await.unwrap();
        assert_eq!(stored.status, HarnessSessionState::Terminated);
        assert!(
            stored.billing.is_some(),
            "the reservation waits to be settled"
        );
        assert!(env.billing.ended.lock().unwrap().is_empty());

        env.billing.fail_end.store(false, Ordering::SeqCst);
        env.svc.reap().await.unwrap();
        assert_eq!(
            *env.billing.ended.lock().unwrap(),
            vec![(session.id, SessionEnd::Closed)]
        );
        let settled = env.svc.get(&env.caller, session.id).await.unwrap();
        assert!(settled.billing.is_none());
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_stored_profile_above_the_session_ttl_starts_no_session_and_reserves_nothing() {
    bounded(async {
        let cfg = SessionConfig {
            max_ttl: Duration::from_secs(1800),
            ..session_config()
        };
        let env = env("harness_profile_above_ttl", cfg).await;

        let refused = env
            .svc
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap_err();

        assert_eq!(
            refused,
            SessionError::Invalid(
                "max_session_seconds cannot exceed the harness session_ttl of 1800 seconds"
                    .to_owned()
            )
        );
        assert!(env.runner.created.lock().unwrap().is_empty());
        assert!(env.billing.reserved.lock().unwrap().is_empty());
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_session_timeout_narrows_the_lifetime_it_reserves_runs_and_expires_for() {
    bounded(async {
        let env = env("harness_session_timeout_narrows", session_config()).await;
        let mut request = env.request(Harness::ClaudeCode, &[]);
        request.request.timeout_seconds = Some(900);

        let session = env.svc.create(&env.caller, request).await.unwrap();

        assert_eq!(session.max_session_seconds, 900);
        let lifetime = session.expires_at.duration_since(session.created_at).as_secs();
        assert!(
            (890..=900).contains(&lifetime),
            "the session expires at the asked time, not the profile's 3600 seconds: {lifetime}"
        );
        assert_eq!(*env.billing.reserved_seconds.lock().unwrap(), [900]);
        let created = env.runner.created.lock().unwrap().clone();
        assert_eq!(created[0].resources.max_lifetime_secs, 900);
        assert_eq!(created[0].max_turn_seconds, 600);

        let mut short = env.request(Harness::ClaudeCode, &[]);
        short.request.timeout_seconds = Some(300);
        env.svc.create(&env.caller, short).await.unwrap();
        let created = env.runner.created.lock().unwrap().clone();
        assert_eq!(
            created[1].max_turn_seconds, 300,
            "a turn cannot outlive the narrowed session"
        );
        assert_eq!(*env.billing.reserved_seconds.lock().unwrap(), [900, 300]);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_session_timeout_of_zero_or_above_the_profile_is_refused_before_anything_is_reserved() {
    bounded(async {
        let env = env("harness_session_timeout_refused", session_config()).await;
        for (asked, reason) in [
            (
                3601,
                "timeout_s 3601 is above the profile's max_session_seconds 3600",
            ),
            (0, "timeout_s must be greater than 0"),
        ] {
            let mut request = env.request(Harness::ClaudeCode, &[]);
            request.request.timeout_seconds = Some(asked);

            let refused = env.svc.create(&env.caller, request).await.unwrap_err();

            assert_eq!(refused, SessionError::Invalid(reason.to_owned()));
        }
        assert!(env.billing.reserved.lock().unwrap().is_empty());
        assert!(env.runner.created.lock().unwrap().is_empty());
        let mut at_profile = env.request(Harness::ClaudeCode, &[]);
        at_profile.request.timeout_seconds = Some(3600);
        let session = env.svc.create(&env.caller, at_profile).await.unwrap();
        assert_eq!(session.max_session_seconds, 3600);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_session_key_cannot_start_a_session() {
    bounded(async {
        let env = env("harness_session_key_creates", session_config()).await;
        let session = env
            .svc
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();
        let by_session_key = caller_of(&env.ids, session.session_key.unwrap().ulid(), false);
        let refused = env
            .svc
            .create(&by_session_key, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap_err();
        assert_eq!(refused, SessionError::Forbidden);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn turn_seconds_are_held_to_the_time_the_turn_has_been_open() {
    bounded(async {
        let env = env("harness_turn_time_bound", session_config()).await;
        let session = env
            .svc
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();
        env.svc.begin_turn(&env.caller, session.id, None).await.unwrap();
        env.svc
            .end_turn(&env.caller, session.id, &report(0, 100_000))
            .await
            .unwrap();
        let seen = env.billing.reports.lock().unwrap().clone();
        assert_eq!(seen.len(), 1);
        assert!(seen[0].seconds <= 30, "{}", seen[0].seconds);
        env.close().await;
    })
    .await;
}

#[derive(Clone)]
struct BrokenListings {
    inner: PgHarnessSessionRepo,
    broken: Arc<AtomicBool>,
}

impl BrokenListings {
    fn check(&self) -> Result<(), HarnessRepoError> {
        if self.broken.load(Ordering::SeqCst) {
            return Err(HarnessRepoError::Db("listing unavailable".to_owned()));
        }
        Ok(())
    }
}

impl HarnessSessionRepo for BrokenListings {
    async fn create(
        &self,
        w: &KeyWrite,
        audit: &AuditEntry,
        key: &NewKey,
        secret: &IssuedSecret,
        session: &NewHarnessSession,
    ) -> Result<StoredHarnessSession, HarnessRepoError> {
        self.inner.create(w, audit, key, secret, session).await
    }

    async fn get(
        &self,
        id: HarnessSessionId,
    ) -> Result<Option<StoredHarnessSession>, HarnessRepoError> {
        self.inner.get(id).await
    }

    async fn list_team(&self, team: TeamId) -> Result<Vec<StoredHarnessSession>, HarnessRepoError> {
        self.inner.list_team(team).await
    }

    async fn apply(
        &self,
        w: &KeyWrite,
        audit: &AuditEntry,
        id: HarnessSessionId,
        event: SessionEvent,
    ) -> Result<StoredHarnessSession, HarnessRepoError> {
        self.inner.apply(w, audit, id, event).await
    }

    async fn heartbeat(
        &self,
        id: HarnessSessionId,
        at: jiff::Timestamp,
    ) -> Result<(), HarnessRepoError> {
        self.inner.heartbeat(id, at).await
    }

    async fn live_of_parent(
        &self,
        parent: ApiKeyId,
    ) -> Result<Vec<HarnessSessionId>, HarnessRepoError> {
        self.inner.live_of_parent(parent).await
    }

    async fn due(
        &self,
        now: jiff::Timestamp,
        before: jiff::Timestamp,
        limit: u32,
    ) -> Result<Vec<DueSession>, HarnessRepoError> {
        self.inner.due(now, before, limit).await
    }

    async fn parent_grants(
        &self,
        parent: ApiKeyId,
        team: TeamId,
    ) -> Result<ParentGrants, HarnessRepoError> {
        self.inner.parent_grants(parent, team).await
    }

    async fn record_billing(
        &self,
        id: HarnessSessionId,
        from_turns: u32,
        add_seconds: u64,
        next: Option<SessionBillingState>,
    ) -> Result<bool, HarnessRepoError> {
        self.inner
            .record_billing(id, from_turns, add_seconds, next)
            .await
    }

    async fn clear_billing(&self, id: HarnessSessionId) -> Result<(), HarnessRepoError> {
        self.inner.clear_billing(id).await
    }

    async fn note_settlement_attempt(&self, id: HarnessSessionId) -> Result<(), HarnessRepoError> {
        self.inner.note_settlement_attempt(id).await
    }

    async fn billing_unsettled(
        &self,
        limit: u32,
    ) -> Result<Vec<StoredHarnessSession>, HarnessRepoError> {
        self.check()?;
        self.inner.billing_unsettled(limit).await
    }

    async fn billing_live(
        &self,
        limit: u32,
    ) -> Result<Vec<(HarnessSessionId, OperationId)>, HarnessRepoError> {
        self.check()?;
        self.inner.billing_live(limit).await
    }
}

#[tokio::test]
async fn a_reap_tick_whose_billing_listings_fail_still_ends_a_silent_session_and_revokes_its_key() {
    bounded(async {
        let env = env("harness_reap_billing_down", session_config()).await;
        let silent = env
            .svc
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();
        env.backdate(silent.id, "1 hour", "-5 minutes").await;
        let broken = Arc::new(AtomicBool::new(true));
        let service = SessionService::new(
            SessionParts {
                sessions: BrokenListings {
                    inner: PgHarnessSessionRepo::new(&env.pools),
                    broken: Arc::clone(&broken),
                },
                profiles: PgSandboxProfileRepo::new(&env.pools),
                runner: Runner(Arc::clone(&env.runner)),
                ids: UlidGen,
                clock: SystemClock,
                rng: OsSecretRng,
                billing: Billing(Arc::clone(&env.billing)),
            },
            session_config(),
        );
        assert_eq!(service.reap().await.unwrap(), 1);
        assert_eq!(
            env.svc.get(&env.caller, silent.id).await.unwrap().status,
            HarnessSessionState::Lost
        );
        assert_eq!(
            env.key_row(silent.session_key.unwrap()).await.state,
            "revoked"
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn sessions_whose_settlement_keeps_failing_do_not_starve_a_healthy_one() {
    bounded(async {
        let cfg = SessionConfig {
            settle_page: 2,
            ..session_config()
        };
        let env = env("harness_settle_rotation", cfg).await;
        let mut ids = Vec::new();
        for _ in 0..3 {
            let session = env
                .svc
                .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
                .await
                .unwrap();
            ids.push(session.id);
        }
        env.billing.fail_end.store(true, Ordering::SeqCst);
        env.svc
            .end_for_parent(ApiKeyId::new(env.ids.key))
            .await
            .unwrap();
        env.billing.fail_end.store(false, Ordering::SeqCst);
        *env.billing.fail_for.lock().unwrap() = vec![ids[0], ids[1]];
        env.svc.reap().await.unwrap();
        env.svc.reap().await.unwrap();
        let ended = env.billing.ended.lock().unwrap().clone();
        assert_eq!(ended, vec![(ids[2], SessionEnd::Closed)]);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_runner_gets_the_profile_limits_the_declared_model_and_the_gateway_callback() {
    bounded(async {
        let env = env("harness_runner_request", session_config()).await;
        let session = env
            .svc
            .create(&env.caller, env.request(Harness::ClaudeCode, &["claude"]))
            .await
            .unwrap();
        let created = env.runner.created.lock().unwrap().clone();
        assert_eq!(created.len(), 1);
        let request = &created[0];
        assert_eq!(request.session_id, session.id.ulid());
        assert_eq!(request.model, "claude");
        assert_eq!(request.max_turn_seconds, 600);
        assert_eq!(request.resources.max_lifetime_secs, 3600);
        assert!(request.egress.is_empty());
        assert_eq!(
            request.callback_base_url.as_str(),
            "https://gateway.test/harness/v1"
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_session_that_names_no_model_and_inherits_none_is_refused() {
    bounded(async {
        let env = env("harness_no_model", session_config()).await;
        let mut request = env.request(Harness::ClaudeCode, &[]);
        request.models.clear();
        let refused = env.svc.create(&env.caller, request).await.unwrap_err();
        assert!(matches!(refused, SessionError::Invalid(_)), "{refused:?}");
        assert!(env.runner.created.lock().unwrap().is_empty());
        assert_eq!(
            env.billing.reserved.lock().unwrap().len(),
            env.billing.released.lock().unwrap().len()
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_silent_session_is_lost_only_when_the_runner_no_longer_holds_it() {
    bounded(async {
        let env = env("harness_reaper_probe", session_config()).await;
        let create = || {
            env.svc
                .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
        };
        let held = create().await.unwrap();
        let finished = create().await.unwrap();
        let unreachable = create().await.unwrap();
        let answers = |state: Option<&str>| {
            *env.runner
                .alive_state
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = state.map(str::to_owned);
        };

        env.backdate(held.id, "1 hour", "-5 minutes").await;
        answers(Some("idle"));
        assert_eq!(env.svc.reap().await.unwrap(), 0);
        let kept = env.svc.get(&env.caller, held.id).await.unwrap();
        assert_eq!(kept.status, HarnessSessionState::Ready);
        let renewed = kept.heartbeat_at.unwrap();
        assert!(renewed > jiff::Timestamp::now() - jiff::SignedDuration::from_secs(60));

        answers(Some("terminated"));
        env.backdate(finished.id, "1 hour", "-5 minutes").await;
        assert_eq!(env.svc.reap().await.unwrap(), 1);
        answers(None);
        env.backdate(unreachable.id, "1 hour", "-5 minutes").await;
        assert_eq!(env.svc.reap().await.unwrap(), 1);
        for (session, status) in [
            (&held, HarnessSessionState::Ready),
            (&finished, HarnessSessionState::Lost),
            (&unreachable, HarnessSessionState::Lost),
        ] {
            assert_eq!(
                env.svc.get(&env.caller, session.id).await.unwrap().status,
                status
            );
        }
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_harness_session_gauge_reports_every_state_under_the_closed_state_label() {
    bounded(async {
        let env = env("harness_session_gauge", session_config()).await;
        let kept = env
            .svc
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();
        let ended = env
            .svc
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();
        env.svc.delete(&env.caller, ended.id).await.unwrap();
        assert_eq!(kept.status, HarnessSessionState::Ready);

        let source = HarnessSessionSource::new(PgHarnessSessionRepo::new(&env.pools));
        let samples = source.collect().await;

        let by_state: Vec<(String, f64)> = samples
            .iter()
            .map(|sample| {
                assert_eq!(sample.name, "litellm_harness_sessions");
                let [("state", state)] = sample.labels.as_slice() else {
                    panic!("the state is the only label: {:?}", sample.labels);
                };
                (state.clone(), sample.value)
            })
            .collect();
        let expected: Vec<(String, f64)> = HarnessSessionState::ALL
            .iter()
            .map(|state| {
                let count = match state {
                    HarnessSessionState::Ready | HarnessSessionState::Terminated => 1.0,
                    _ => 0.0,
                };
                (state.name().to_owned(), count)
            })
            .collect();
        assert_eq!(by_state, expected);
        env.close().await;
    })
    .await;
}
