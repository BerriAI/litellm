//! Organization e-mail domain claims, their DNS verification task, and identity link
//! administration (plan Task 22; design §8.21.5, §8.21.12, §8.21.14; E-T4-1, E-T4-2).
//!
//! `FakeDns` is a `DnsTxtResolver` that hands the verification code the TXT answers a case
//! chose. It only supplies DNS query results as input, so the cases exercise this repository's
//! matching and state machine without a network. It does not claim to reproduce the bytes of a
//! real DNS response. The two live cases use the real `TxtResolver` and skip without the
//! variables they name.

use std::collections::BTreeMap;
use std::net::IpAddr;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::join_all;
use litellm_app::UlidGen;
use litellm_app::auth::{AuthError, RequestContext};
use litellm_app::identity::directory::IdentityDirectory;
use litellm_app::identity::domains::{
    DomainClaimVerify, DomainsError, EmailDomains, IdentityLinks, VerifyOutcome,
};
use litellm_app::identity::sessions::{IssuedSession, Sessions};
use litellm_app::jobs::{Job, Schedule};
use litellm_app::license::LicenseHandle;
use litellm_domain::authz::{Role, RoleScope, role_rank};
use litellm_domain::identity::login::{
    IdentityChannel, LoginPlan, MAX_PENDING_CLAIMS_PER_ORG, PENDING_CLAIM_TTL,
    VERIFY_NOW_MIN_INTERVAL, claim_expired, email_domain_of, may_open_claim, normalize_domain,
    verify_now_due,
};
use litellm_domain::identity::mapping::RoleDiff;
use litellm_domain::ids::{
    ApiKeyId, EmailDomainClaimId, EventId, IdentityProviderId, InstanceId, MembershipId, OrgId,
    TeamId, UserId, UserIdentityId,
};
use litellm_infra_http::TxtResolver;
use litellm_infra_postgres::identity::{PgDomainRepo, PgIdentityRepo, PgUserIdentityRepo};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::logins::PgLoginRepo;
use litellm_infra_redis::{KeySpace, RedisSessionStore};
use litellm_ports::identity::{
    AppliedPlan, DnsTxtResolver, IdpError, LoginIds, LoginRepo, LoginRepoError, MergeError,
};
use litellm_ports::jobs::{JobError, JobName, LeaderEpoch, LeaderLease};
use litellm_ports::tenancy::{Actor, AuditActorKind, AuditEntry};
use litellm_test_suite::redis::TestRedis;
use litellm_test_suite::tenant::{fixture_key_hash, fixture_key_prefix};
use serde_json::json;
use tokio::sync::Notify;
use ulid::Ulid;

use super::faults::{DomainSwitches, FlakyDomain};
use crate::app::keys::{Fx, TestClock, fixture};
use crate::app::tenancy::{at, session};
use crate::infra_redis::limiter::connect;
use crate::support::bounded;

const JOB: &str = "domain_claim_verify";

type Sess = Sessions<PgLoginRepo, RedisSessionStore, TestClock, PgIdentityRepo>;

#[derive(Clone)]
enum Answer {
    Records(Vec<String>),
    Fail,
    Hang,
    /// Signals `entered`, waits for `release`, then answers with the records.
    Gate {
        entered: Arc<Notify>,
        release: Arc<Notify>,
        records: Vec<String>,
    },
}

#[derive(Clone, Default)]
struct FakeDns(Arc<Mutex<BTreeMap<String, Answer>>>);

impl FakeDns {
    fn set(&self, domain: &str, answer: Answer) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(format!("_litellm-verify.{domain}"), answer);
    }
}

impl DnsTxtResolver for FakeDns {
    async fn txt(&self, name: &str) -> Result<Vec<String>, IdpError> {
        let answer = self
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(name)
            .cloned();
        match answer {
            Some(Answer::Records(records)) => Ok(records),
            Some(Answer::Fail) => Err(IdpError::Unavailable),
            Some(Answer::Hang) => std::future::pending().await,
            Some(Answer::Gate {
                entered,
                release,
                records,
            }) => {
                entered.notify_one();
                release.notified().await;
                Ok(records)
            }
            None => Ok(Vec::new()),
        }
    }
}

fn ctx() -> RequestContext {
    RequestContext {
        peer: IpAddr::from([10, 0, 0, 2]),
        client_ip: IpAddr::from([203, 0, 113, 9]),
        route: "/admin/v1/user-identities".to_owned(),
        trusted_peer: false,
        identity_headers: BTreeMap::new(),
        method: "POST".to_owned(),
        webhook_headers: BTreeMap::new(),
    }
}

struct Rig {
    fx: Fx,
    _redis: TestRedis,
    dns: FakeDns,
    domains: EmailDomains<PgDomainRepo, FakeDns, UlidGen>,
    job: DomainClaimVerify<PgDomainRepo, FakeDns>,
    links: IdentityLinks<PgUserIdentityRepo, UlidGen>,
    sessions: Sess,
    logins: PgLoginRepo,
}

impl Rig {
    async fn new(case: &str) -> Rig {
        let fx = fixture(case).await;
        let redis = TestRedis::new(case).unwrap();
        let identity = PgIdentityRepo::new(&fx.h.pools);
        let logins = PgLoginRepo::new(&fx.h.pools);
        let directory = IdentityDirectory::load(identity).await.unwrap();
        let store = RedisSessionStore::new(connect(&redis).await, KeySpace::new(redis.prefix()));
        let sessions = Sessions::new(
            Arc::new(logins.clone()),
            store,
            directory,
            fx.clock.clone(),
            Arc::new(litellm_infra_postgres::audit::PgAuditSink::new(&fx.h.pools)),
        );
        let dns = FakeDns::default();
        let domain_repo = PgDomainRepo::new(&fx.h.pools, Arc::new(UlidGen));
        Rig {
            domains: EmailDomains::new(domain_repo.clone(), dns.clone(), UlidGen),
            job: DomainClaimVerify {
                repo: domain_repo,
                resolver: dns.clone(),
            },
            links: IdentityLinks::new(
                PgUserIdentityRepo::new(&fx.h.pools),
                UlidGen,
                LicenseHandle::new().0,
            ),
            fx,
            _redis: redis,
            dns,
            sessions,
            logins,
        }
    }

    fn root(&self) -> &Actor {
        &self.fx.h.root
    }

    async fn org(&self, name: &str) -> OrgId {
        self.fx.h.org(name).await
    }

    async fn user(&self, email: &str, home: Option<OrgId>) -> UserId {
        let id = UserId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO users (id, email, home_org_id) VALUES ($1, $2, $3)",
            to_uuid(id.ulid()),
            email,
            home.map(|o| to_uuid(o.ulid()))
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
        id
    }

    async fn member(&self, user: UserId, org: OrgId, team: Option<TeamId>, role: &str) {
        sqlx::query!(
            "INSERT INTO memberships (id, user_id, org_id, team_id, role) VALUES ($1, $2, $3, $4, $5)",
            to_uuid(Ulid::new()),
            to_uuid(user.ulid()),
            to_uuid(org.ulid()),
            team.map(|t| to_uuid(t.ulid())),
            role
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
    }

    async fn platform_role(&self, user: UserId, role: &str) {
        sqlx::query!(
            "UPDATE users SET platform_role = $2 WHERE id = $1",
            to_uuid(user.ulid()),
            role
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
    }

    async fn set_status(&self, user: UserId, status: &str) {
        sqlx::query!(
            "UPDATE users SET status = $2 WHERE id = $1",
            to_uuid(user.ulid()),
            status
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
    }

    /// A user homed in `org` who is its `org_admin`, with the matching actor and a live session.
    async fn org_admin(&self, org: OrgId) -> (UserId, Actor) {
        let user = self
            .user(&format!("admin-{}@example.test", Ulid::new()), Some(org))
            .await;
        self.member(user, org, None, "org_admin").await;
        (user, session(user, at(Role::OrgAdmin, RoleScope::Org(org))))
    }

    async fn provider(&self, owner: Option<OrgId>) -> IdentityProviderId {
        let id = IdentityProviderId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO identity_providers (id, owner_org, name, kind, config, max_role)
             VALUES ($1, $2, $3, 'oidc', $4, 'member')",
            to_uuid(id.ulid()),
            owner.map(|o| to_uuid(o.ulid())),
            format!("provider-{id}"),
            json!({})
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
        id
    }

    async fn link(
        &self,
        user: UserId,
        provider: IdentityProviderId,
        channel: &str,
    ) -> UserIdentityId {
        let id = UserIdentityId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO user_identities (id, user_id, provider_id, subject, channel, linked_by)
             VALUES ($1, $2, $3, $4, $5, 'test')",
            to_uuid(id.ulid()),
            to_uuid(user.ulid()),
            to_uuid(provider.ulid()),
            Ulid::new().to_string(),
            channel
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
        id
    }

    async fn key(&self, org: OrgId, team: TeamId, owner: UserId) -> ApiKeyId {
        let id = ApiKeyId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO api_keys (id, lineage_root_id, org_id, team_id, state, owner_user_id,
                                   key_hash, key_prefix, issued_at)
             VALUES ($1, $1, $2, $3, 'active', $4, $5, $6, now())",
            to_uuid(id.ulid()),
            to_uuid(org.ulid()),
            to_uuid(team.ulid()),
            to_uuid(owner.ulid()),
            fixture_key_hash(id.ulid()),
            fixture_key_prefix(id.ulid())
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
        id
    }

    async fn issue(&self, user: UserId) -> IssuedSession {
        self.sessions.issue(user, None, &ctx()).await.unwrap()
    }

    async fn alive(&self, s: &IssuedSession) -> bool {
        match self
            .sessions
            .authenticate(&s.session_id, None, None, false, &ctx())
            .await
        {
            Ok(_) => true,
            Err(AuthError::Unauthenticated) => false,
            Err(other) => panic!("session check failed: {other:?}"),
        }
    }

    async fn epoch(&self, user: UserId) -> i64 {
        sqlx::query_scalar!(
            "SELECT session_epoch FROM users WHERE id = $1",
            to_uuid(user.ulid())
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap()
    }

    async fn status(&self, user: UserId) -> String {
        sqlx::query_scalar!(
            "SELECT status FROM users WHERE id = $1",
            to_uuid(user.ulid())
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap()
    }

    async fn usage(&self, name: &str) -> i64 {
        sqlx::query_scalar!("SELECT value FROM license_usage WHERE name = $1", name)
            .fetch_one(&self.fx.h.pool)
            .await
            .unwrap()
    }

    async fn set_usage(&self, name: &str, value: i64) {
        sqlx::query!(
            "UPDATE license_usage SET value = $2 WHERE name = $1",
            name,
            value
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
    }

    async fn identities_of(&self, user: UserId) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM user_identities WHERE user_id = $1"#,
            to_uuid(user.ulid())
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap()
    }

    async fn memberships_of(&self, user: UserId) -> Vec<(Option<Ulid>, String)> {
        let mut rows: Vec<_> = sqlx::query!(
            "SELECT team_id, role FROM memberships WHERE user_id = $1",
            to_uuid(user.ulid())
        )
        .fetch_all(&self.fx.h.pool)
        .await
        .unwrap()
        .into_iter()
        .map(|m| (m.team_id.map(Ulid::from), m.role))
        .collect();
        rows.sort();
        rows
    }

    async fn key_owner(&self, key: ApiKeyId) -> Ulid {
        sqlx::query_scalar!(
            r#"SELECT owner_user_id AS "owner!" FROM api_keys WHERE id = $1"#,
            to_uuid(key.ulid())
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .map(Ulid::from)
        .unwrap()
    }

    /// `(status, verified_by, last_checked_at is set)` of a claim.
    async fn claim_state(&self, id: EmailDomainClaimId) -> (String, Option<String>, bool) {
        let r = sqlx::query!(
            r#"SELECT status, verified_by, (last_checked_at IS NOT NULL) AS "checked!"
                 FROM org_email_domains WHERE id = $1"#,
            to_uuid(id.ulid())
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap();
        (r.status, r.verified_by, r.checked)
    }

    async fn audits(&self, action: &str) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = $1"#,
            action
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap()
    }

    async fn elect(&self, epoch: u64, held: u64) -> LeaderLease {
        sqlx::query!(
            "INSERT INTO job_runs (job_name, leader_epoch) VALUES ($1, $2)
             ON CONFLICT (job_name) DO UPDATE SET leader_epoch = EXCLUDED.leader_epoch",
            JOB,
            i64::try_from(held).unwrap()
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
        LeaderLease {
            job: JobName(JOB),
            epoch: LeaderEpoch(epoch),
            instance: InstanceId::new(Ulid::new()),
            last_started: None,
        }
    }

    /// Claims `domain` for the fixture organization as the platform admin; returns the claim id
    /// and the exact TXT value that proves it.
    async fn claim(&self, domain: &str) -> (EmailDomainClaimId, String) {
        let info = self
            .domains
            .claim(self.root(), self.fx.org, domain)
            .await
            .unwrap();
        (info.id, info.txt_value.expose().to_owned())
    }
}

#[test]
fn domain_normalization_table() {
    let same = [
        ("Example.COM", "example.com"),
        ("example.com.", "example.com"),
        ("sub.Example.Co.Uk", "sub.example.co.uk"),
        ("b\u{fc}cher.de", "xn--bcher-kva.de"),
        ("B\u{dc}CHER.DE.", "xn--bcher-kva.de"),
        ("xn--bcher-kva.de", "xn--bcher-kva.de"),
        ("a-b.example", "a-b.example"),
    ];
    for (raw, normal) in same {
        assert_eq!(normalize_domain(raw).as_deref(), Some(normal), "{raw}");
    }
    let rejected = [
        "",
        ".",
        "example",
        "localhost",
        "1.2.3.4",
        "0x7f.1",
        "a_b.example",
        "exa mple.example",
        " example.example",
        "ex%61mple.example",
        "a..example",
        "..example",
        "-a.example",
        "a-.example",
        "foo.c0m",
        "foo.e",
        "x@example.example",
        "example.example:443",
        "[::1]",
        "example.example..",
    ];
    for raw in rejected {
        assert_eq!(normalize_domain(raw), None, "{raw:?}");
    }
    let long_label = format!("{}.example", "a".repeat(64));
    assert_eq!(normalize_domain(&long_label), None);
    let ok_label = format!("{}.example", "a".repeat(63));
    assert_eq!(normalize_domain(&ok_label), Some(ok_label));
    assert_eq!(
        email_domain_of("Anna@B\u{dc}CHER.De.").as_deref(),
        Some("xn--bcher-kva.de")
    );
    assert_eq!(
        email_domain_of("a@b@Example.COM").as_deref(),
        Some("example.com")
    );
    assert_eq!(email_domain_of("@example.com"), None);
    assert_eq!(email_domain_of("anna@"), None);
    assert_eq!(email_domain_of("no-at-sign.example"), None);
}

#[tokio::test]
async fn domain_is_claimable_by_only_one_org() {
    bounded(async {
        let rig = Rig::new("domains_unique").await;
        let (a, b) = (rig.fx.org, rig.org("beta").await);
        let (_, admin_a) = rig.org_admin(a).await;
        let (_, admin_b) = rig.org_admin(b).await;

        let first = rig
            .domains
            .claim(&admin_a, a, "Acme.Example.")
            .await
            .unwrap();
        assert_eq!(first.txt_name, "_litellm-verify.acme.example");
        let value = first.txt_value.expose().to_owned();
        assert!(value.starts_with("litellm-verify="));
        assert!(value.len() >= "litellm-verify=".len() + 43, "{value}");

        for variant in ["acme.example", "ACME.EXAMPLE", "acme.example."] {
            assert_eq!(
                rig.domains.claim(&admin_b, b, variant).await.unwrap_err(),
                DomainsError::AlreadyClaimed,
                "pending claim holds {variant}"
            );
        }
        assert_eq!(
            rig.domains.claim(&admin_b, b, "1.2.3.4").await.unwrap_err(),
            DomainsError::InvalidDomain
        );
        assert_eq!(
            rig.domains
                .claim(&admin_a, b, "other.example")
                .await
                .unwrap_err(),
            DomainsError::Forbidden,
            "an organization admin claims only for its own organization"
        );

        rig.domains.approve(rig.root(), first.id).await.unwrap();
        assert_eq!(
            rig.domains
                .claim(&admin_b, b, "acme.example")
                .await
                .unwrap_err(),
            DomainsError::AlreadyClaimed,
            "a verified claim holds the domain"
        );
        assert_eq!(
            rig.domains.revoke(&admin_a, first.id).await.unwrap_err(),
            DomainsError::Forbidden
        );

        rig.domains.revoke(rig.root(), first.id).await.unwrap();
        let second = rig
            .domains
            .claim(&admin_b, b, "acme.example")
            .await
            .unwrap();
        assert_ne!(second.txt_value.expose(), value);
        assert_eq!(
            rig.domains.revoke(rig.root(), first.id).await.unwrap_err(),
            DomainsError::NotFound
        );

        let idn_a = rig
            .domains
            .claim(&admin_a, a, "b\u{fc}cher.example")
            .await
            .unwrap();
        assert_eq!(idn_a.txt_name, "_litellm-verify.xn--bcher-kva.example");
        assert_eq!(
            rig.domains
                .claim(&admin_b, b, "xn--bcher-kva.example")
                .await
                .unwrap_err(),
            DomainsError::AlreadyClaimed,
            "the Unicode and punycode spellings are one domain"
        );
    })
    .await;
}

#[tokio::test]
async fn an_org_admin_withdraws_its_own_pending_claim_and_nothing_else() {
    bounded(async {
        let rig = Rig::new("domains_withdraw").await;
        let (a, b) = (rig.fx.org, rig.org("beta").await);
        let (_, admin_a) = rig.org_admin(a).await;
        let (_, admin_b) = rig.org_admin(b).await;

        let own = rig
            .domains
            .claim(&admin_a, a, "withdraw.example")
            .await
            .unwrap();
        assert_eq!(
            rig.domains.revoke(&admin_b, own.id).await.unwrap_err(),
            DomainsError::Forbidden,
            "another organization's admin cannot withdraw the claim"
        );
        assert_eq!(rig.claim_state(own.id).await.0, "pending");
        assert_eq!(rig.audits("email_domain.revoke").await, 0);

        rig.domains.revoke(&admin_a, own.id).await.unwrap();
        assert_eq!(rig.claim_state(own.id).await.0, "revoked");
        assert_eq!(rig.audits("email_domain.revoke").await, 1);
        assert_eq!(
            rig.domains.revoke(&admin_a, own.id).await.unwrap_err(),
            DomainsError::Forbidden,
            "a revoked claim is nobody's to withdraw but the platform's"
        );
        rig.domains
            .claim(&admin_b, b, "withdraw.example")
            .await
            .expect("the withdrawn claim freed the domain");

        let verified = rig
            .domains
            .claim(&admin_a, a, "verified.example")
            .await
            .unwrap();
        rig.domains.approve(rig.root(), verified.id).await.unwrap();
        assert_eq!(
            rig.domains.revoke(&admin_a, verified.id).await.unwrap_err(),
            DomainsError::Forbidden,
            "a verified claim is revoked by the platform only"
        );
        assert_eq!(rig.claim_state(verified.id).await.0, "verified");

        let pending = rig
            .domains
            .claim(&admin_a, a, "platform-withdraws.example")
            .await
            .unwrap();
        rig.domains.revoke(rig.root(), pending.id).await.unwrap();
        assert_eq!(rig.claim_state(pending.id).await.0, "revoked");
    })
    .await;
}

#[tokio::test]
async fn concurrent_claims_have_one_winner() {
    bounded(async {
        let rig = Rig::new("domains_race").await;
        let mut orgs = vec![rig.fx.org];
        for i in 0..5 {
            orgs.push(rig.org(&format!("race-{i}")).await);
        }
        let outcomes = join_all(
            orgs.iter()
                .map(|org| rig.domains.claim(rig.root(), *org, "race.example")),
        )
        .await;
        assert_eq!(outcomes.iter().filter(|o| o.is_ok()).count(), 1);
        assert!(
            outcomes
                .iter()
                .filter_map(|o| o.as_ref().err())
                .all(|e| *e == DomainsError::AlreadyClaimed)
        );
        let held = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM org_email_domains WHERE domain = 'race.example'"#
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(held, 1);
    })
    .await;
}

#[tokio::test]
async fn manual_approval_by_platform_admin_only() {
    bounded(async {
        let rig = Rig::new("domains_approve").await;
        let (a, b) = (rig.fx.org, rig.org("beta").await);
        let (_, admin_a) = rig.org_admin(a).await;
        let (_, admin_b) = rig.org_admin(b).await;
        let info = rig
            .domains
            .claim(&admin_a, a, "approve.example")
            .await
            .unwrap();
        let before = rig.fx.h.revision(a).await;

        for actor in [&admin_a, &admin_b] {
            assert_eq!(
                rig.domains.approve(actor, info.id).await.unwrap_err(),
                DomainsError::Forbidden
            );
        }
        assert_eq!(rig.claim_state(info.id).await.0, "pending");
        assert_eq!(rig.fx.h.revision(a).await, before);

        rig.domains.approve(rig.root(), info.id).await.unwrap();
        let (status, by, _) = rig.claim_state(info.id).await;
        assert_eq!(status, "verified");
        assert_eq!(by, Some(format!("manual:{}", rig.root().audit_id)));
        assert_eq!(rig.fx.h.revision(a).await, before + 1);
        assert_eq!(rig.audits("email_domain.verify").await, 1);

        assert_eq!(
            rig.domains.approve(rig.root(), info.id).await.unwrap_err(),
            DomainsError::NotFound
        );
        let unknown = EmailDomainClaimId::new(Ulid::new());
        assert_eq!(
            rig.domains.approve(&admin_a, unknown).await.unwrap_err(),
            DomainsError::Forbidden
        );
        assert_eq!(
            rig.domains.approve(rig.root(), unknown).await.unwrap_err(),
            DomainsError::NotFound
        );

        let at_revoke = rig.fx.h.revision(a).await;
        rig.domains.revoke(rig.root(), info.id).await.unwrap();
        assert_eq!(rig.fx.h.revision(a).await, at_revoke + 1);
        assert_eq!(rig.claim_state(info.id).await.0, "revoked");
    })
    .await;
}

#[tokio::test]
async fn claim_list_shows_the_challenge_to_its_owner_only() {
    bounded(async {
        let rig = Rig::new("domains_list").await;
        let (a, b) = (rig.fx.org, rig.org("beta").await);
        let (_, admin_a) = rig.org_admin(a).await;
        let (_, admin_b) = rig.org_admin(b).await;
        let info = rig
            .domains
            .claim(&admin_a, a, "list.example")
            .await
            .unwrap();

        let own = rig.domains.list(&admin_a, Some(a)).await.unwrap();
        assert_eq!(own.len(), 1);
        assert_eq!(own[0].challenge.as_ref(), Some(&info));
        assert_eq!(
            rig.domains.list(&admin_b, Some(a)).await.unwrap_err(),
            DomainsError::Forbidden
        );
        assert_eq!(
            rig.domains.list(&admin_a, None).await.unwrap_err(),
            DomainsError::Forbidden
        );
        assert_eq!(rig.domains.list(rig.root(), None).await.unwrap().len(), 1);

        rig.domains.approve(rig.root(), info.id).await.unwrap();
        let verified = rig.domains.list(&admin_a, Some(a)).await.unwrap();
        assert_eq!(verified[0].challenge, None);
    })
    .await;
}

#[tokio::test]
async fn verify_job_decides_on_the_exact_txt_value() {
    bounded(async {
        let rig = Rig::new("domains_job").await;
        let a = rig.fx.org;
        let mut claims = Vec::new();
        for name in [
            "exact", "other", "multi", "suffixed", "prefixed", "embedded", "quoted", "failing",
            "silent",
        ] {
            let domain = format!("{name}.example");
            let (id, value) = rig.claim(&domain).await;
            claims.push((name, domain, id, value));
        }
        let value_of = |name: &str| {
            claims
                .iter()
                .find(|c| c.0 == name)
                .map(|c| (c.1.clone(), c.3.clone()))
                .unwrap()
        };
        let records = |name: &str, shape: &dyn Fn(&str) -> Vec<String>| {
            let (domain, value) = value_of(name);
            rig.dns.set(&domain, Answer::Records(shape(&value)));
        };
        records("exact", &|v| vec![v.to_owned()]);
        records("other", &|_| {
            vec!["v=spf1 -all".to_owned(), "litellm-verify=another".to_owned()]
        });
        records("multi", &|v| {
            vec![
                "v=spf1 -all".to_owned(),
                v.to_owned(),
                "google-site-verification=abc".to_owned(),
            ]
        });
        records("suffixed", &|v| vec![format!("{v}x")]);
        records("prefixed", &|v| vec![format!(" {v}")]);
        records("embedded", &|v| vec![format!("note {v} note")]);
        records("quoted", &|v| vec![format!("\"{v}\"")]);
        rig.dns.set(&value_of("failing").0, Answer::Fail);

        let before = rig.fx.h.revision(a).await;
        let lease = rig.elect(1, 1).await;
        rig.job.run_once(&lease).await.unwrap();

        for (name, _, id, _) in &claims {
            let (status, by, checked) = rig.claim_state(*id).await;
            let verified = matches!(*name, "exact" | "multi");
            assert_eq!(status == "verified", verified, "{name}: {status}");
            assert_eq!(by.as_deref(), verified.then_some("dns"), "{name}");
            assert!(checked || verified, "{name} must be stamped as checked");
        }
        assert_eq!(rig.fx.h.revision(a).await, before + 2);
        let system: Vec<_> = sqlx::query!(
            "SELECT actor_kind, actor_id FROM audit_log WHERE action = 'email_domain.verify'"
        )
        .fetch_all(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(system.len(), 2);
        assert!(
            system
                .iter()
                .all(|r| r.actor_kind == "system" && r.actor_id == JOB)
        );
        for (_, _, _, value) in &claims {
            let token = value.strip_prefix("litellm-verify=").unwrap().to_owned();
            let leaked = sqlx::query_scalar!(
                r#"SELECT (SELECT count(*) FROM audit_log WHERE position($1 in details::text) > 0)
                        + (SELECT count(*) FROM event_outbox WHERE position($1 in metadata::text) > 0)
                          AS "n!""#,
                token
            )
            .fetch_one(&rig.fx.h.pool)
            .await
            .unwrap();
            assert_eq!(leaked, 0, "the challenge token must not reach audit rows");
        }
    })
    .await;
}

#[tokio::test]
async fn verify_job_treats_a_hanging_resolver_as_unverified() {
    bounded(async {
        let rig = Rig::new("domains_job_hang").await;
        let (id, value) = rig.claim("hang.example").await;
        let (healthy, healthy_value) = rig.claim("healthy.example").await;
        rig.dns.set("hang.example", Answer::Hang);
        rig.dns
            .set("healthy.example", Answer::Records(vec![healthy_value]));
        assert!(value.starts_with("litellm-verify="));

        let lease = rig.elect(1, 1).await;
        rig.job.run_once(&lease).await.unwrap();

        assert_eq!(
            rig.claim_state(id).await,
            ("pending".to_owned(), None, true)
        );
        assert_eq!(rig.claim_state(healthy).await.0, "verified");
    })
    .await;
}

#[tokio::test]
async fn verify_job_of_a_deposed_leader_changes_nothing() {
    bounded(async {
        let rig = Rig::new("domains_job_fenced").await;
        let (id, value) = rig.claim("fenced.example").await;
        rig.dns.set("fenced.example", Answer::Records(vec![value]));

        let stale = rig.elect(1, 2).await;
        let err = rig.job.run_once(&stale).await.unwrap_err();

        assert!(matches!(err, JobError::Fenced { .. }), "{err:?}");
        assert_eq!(
            rig.claim_state(id).await,
            ("pending".to_owned(), None, false)
        );
        assert_eq!(rig.audits("email_domain.verify").await, 0);
    })
    .await;
}

#[tokio::test]
async fn verify_now_checks_dns_for_the_claims_own_org() {
    bounded(async {
        let rig = Rig::new("domains_verify_now").await;
        let (a, b) = (rig.fx.org, rig.org("beta").await);
        let (_, admin_a) = rig.org_admin(a).await;
        let (_, admin_b) = rig.org_admin(b).await;
        let info = rig.domains.claim(&admin_a, a, "now.example").await.unwrap();

        assert_eq!(
            rig.domains.verify_now(&admin_a, info.id).await.unwrap(),
            VerifyOutcome::Unverified
        );
        rig.age_claim(info.id, 60, Some(VERIFY_NOW_MIN_INTERVAL.as_secs() + 1))
            .await;
        rig.dns.set(
            "now.example",
            Answer::Records(vec![format!("{}x", info.txt_value.expose())]),
        );
        assert_eq!(
            rig.domains.verify_now(&admin_a, info.id).await.unwrap(),
            VerifyOutcome::Unverified
        );
        rig.age_claim(info.id, 60, Some(VERIFY_NOW_MIN_INTERVAL.as_secs() + 1))
            .await;
        rig.dns.set(
            "now.example",
            Answer::Records(vec![info.txt_value.expose().to_owned()]),
        );
        assert_eq!(
            rig.domains.verify_now(&admin_b, info.id).await.unwrap_err(),
            DomainsError::Forbidden
        );
        assert_eq!(rig.claim_state(info.id).await.0, "pending");
        assert_eq!(
            rig.domains.verify_now(&admin_a, info.id).await.unwrap(),
            VerifyOutcome::Verified
        );
        assert_eq!(rig.claim_state(info.id).await.1.as_deref(), Some("dns"));
    })
    .await;
}

#[tokio::test]
async fn jit_domain_lookup_uses_the_claim_normalization() {
    bounded(async {
        let rig = Rig::new("domains_jit_lookup").await;
        let a = rig.fx.org;
        let (id, _) = rig.claim("b\u{fc}cher.example").await;
        let provider = IdentityProviderId::new(Ulid::new());
        let lookup = |email: &'static str| {
            let logins = rig.logins.clone();
            async move {
                logins
                    .login_facts(provider, "subject", Some(email))
                    .await
                    .unwrap()
                    .verified_domain_org
            }
        };
        assert_eq!(lookup("anna@bucher.example").await, None, "still pending");

        rig.domains.approve(rig.root(), id).await.unwrap();
        for email in [
            "anna@xn--bcher-kva.example",
            "Anna@B\u{dc}CHER.Example",
            "anna@b\u{fc}cher.example.",
        ] {
            assert_eq!(lookup(email).await, Some(a), "{email}");
        }
        assert_eq!(lookup("anna@bucher.example").await, None);
        assert_eq!(lookup("anna@sub.xn--bcher-kva.example").await, None);
    })
    .await;
}

#[tokio::test]
async fn verify_job_marks_verified_on_matching_txt() {
    bounded(async {
        let Some(env) = litellm_test_suite::live::require(
            "app::identity::domains::verify_job_marks_verified_on_matching_txt",
            &[
                "LITELLM_TEST_NETWORK",
                "LITELLM_TEST_DNS_TXT_DOMAIN",
                "LITELLM_TEST_DNS_TXT_TOKEN",
            ],
        )
        .unwrap() else {
            return;
        };
        let rig = Rig::new("domains_live_match").await;
        let domain = normalize_domain(&env["LITELLM_TEST_DNS_TXT_DOMAIN"]).unwrap();
        let id = EmailDomainClaimId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO org_email_domains (id, domain, org_id, status, challenge_token)
             VALUES ($1, $2, $3, 'pending', $4)",
            to_uuid(id.ulid()),
            domain,
            to_uuid(rig.fx.org.ulid()),
            env["LITELLM_TEST_DNS_TXT_TOKEN"]
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        let job = DomainClaimVerify {
            repo: PgDomainRepo::new(&rig.fx.h.pools, Arc::new(UlidGen)),
            resolver: TxtResolver::system().unwrap(),
        };

        let lease = rig.elect(1, 1).await;
        job.run_once(&lease).await.unwrap();

        assert_eq!(rig.claim_state(id).await.0, "verified");
    })
    .await;
}

#[tokio::test]
async fn verify_job_leaves_pending_without_txt() {
    bounded(async {
        let Some(_) = litellm_test_suite::live::require(
            "app::identity::domains::verify_job_leaves_pending_without_txt",
            &["LITELLM_TEST_NETWORK"],
        )
        .unwrap() else {
            return;
        };
        let rig = Rig::new("domains_live_absent").await;
        let (id, _) = rig.claim("example.com").await;
        let job = DomainClaimVerify {
            repo: PgDomainRepo::new(&rig.fx.h.pools, Arc::new(UlidGen)),
            resolver: TxtResolver::system().unwrap(),
        };

        let lease = rig.elect(1, 1).await;
        job.run_once(&lease).await.unwrap();

        assert_eq!(
            rig.claim_state(id).await,
            ("pending".to_owned(), None, true)
        );
    })
    .await;
}

/// Two users homed in `org`, both without roles beyond a membership, plus their sessions.
struct Pair {
    from: UserId,
    into: UserId,
    s_from: IssuedSession,
    s_into: IssuedSession,
}

impl Rig {
    async fn pair(&self, org: OrgId, team: TeamId) -> Pair {
        let from = self
            .user(&format!("from-{}@example.test", Ulid::new()), Some(org))
            .await;
        let into = self
            .user(&format!("into-{}@example.test", Ulid::new()), Some(org))
            .await;
        self.member(from, org, Some(team), "member").await;
        self.member(into, org, Some(team), "member").await;
        Pair {
            from,
            into,
            s_from: self.issue(from).await,
            s_into: self.issue(into).await,
        }
    }
}

#[tokio::test]
async fn merge_moves_links_memberships_and_keys_in_one_step() {
    bounded(async {
        let rig = Rig::new("domains_merge_move").await;
        let (a, team) = (rig.fx.org, rig.fx.team);
        let (admin_user, _) = rig.org_admin(a).await;
        let s_admin = rig.issue(admin_user).await;
        let team2 = rig.fx.h.team(a, "second").await;
        let team3 = rig.fx.h.team(a, "third").await;
        let from = rig.user("from@example.test", Some(a)).await;
        let into = rig.user("into@example.test", Some(a)).await;
        rig.member(from, a, Some(team), "viewer").await;
        rig.member(into, a, Some(team), "member").await;
        rig.member(from, a, Some(team2), "team_admin").await;
        rig.member(from, a, Some(team3), "member").await;
        rig.member(into, a, Some(team3), "viewer").await;
        let (pa, pp) = (rig.provider(Some(a)).await, rig.provider(None).await);
        rig.link(from, pa, "org_idp").await;
        rig.link(from, pp, "platform_oidc").await;
        rig.link(into, pa, "saml").await;
        let (k_from, k_into) = (rig.key(a, team, from).await, rig.key(a, team, into).await);
        let (s_from, s_into) = (rig.issue(from).await, rig.issue(into).await);
        rig.set_usage("users", 10).await;
        rig.set_usage("idp_users", 4).await;
        let (e_from, e_into) = (rig.epoch(from).await, rig.epoch(into).await);
        let revision = rig.fx.h.revision(a).await;

        let scim = rig.scim_setup(pa, from, into).await;
        let report = rig.links.merge(rig.root(), from, into).await.unwrap();
        rig.assert_scim_moved(&scim, into).await;

        assert_eq!(
            (
                report.identities,
                report.memberships_moved,
                report.memberships_dropped,
                report.keys
            ),
            (2, 2, 2, 1)
        );
        assert_eq!(rig.identities_of(from).await, 0);
        assert_eq!(rig.identities_of(into).await, 3);
        assert_eq!(rig.memberships_of(from).await, vec![]);
        let mut expected = vec![
            (Some(team.ulid()), "member".to_owned()),
            (Some(team2.ulid()), "team_admin".to_owned()),
            (Some(team3.ulid()), "member".to_owned()),
        ];
        expected.sort();
        assert_eq!(rig.memberships_of(into).await, expected);
        assert_eq!(rig.key_owner(k_from).await, into.ulid());
        assert_eq!(rig.key_owner(k_into).await, into.ulid());
        assert_eq!(rig.status(from).await, "disabled");
        assert_eq!(rig.status(into).await, "active");
        assert_eq!(rig.epoch(from).await, e_from + 1);
        assert_eq!(rig.epoch(into).await, e_into + 1);
        assert!(
            !rig.alive(&s_from).await,
            "the absorbed user's session ends"
        );
        assert!(
            !rig.alive(&s_into).await,
            "the surviving user's old session ends"
        );
        assert!(rig.alive(&s_admin).await);
        assert_eq!(rig.usage("users").await, 9);
        assert_eq!(
            rig.usage("idp_users").await,
            3,
            "two counted users became one"
        );
        assert_eq!(rig.fx.h.revision(a).await, revision + 1);
        assert_eq!(rig.audits("identity.merge").await, 1);
        assert_eq!(rig.audits("identity.merge_source").await, 1);
        let rows = sqlx::query!(
            "SELECT action, target_id, details::text AS \"details!\" FROM audit_log
              WHERE action IN ('identity.merge', 'identity.merge_source') ORDER BY action"
        )
        .fetch_all(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(rows[0].target_id, into.to_string());
        assert_eq!(rows[1].target_id, from.to_string());
        for row in &rows {
            assert!(row.details.contains(&from.to_string()), "{}", row.details);
            assert!(row.details.contains(&into.to_string()), "{}", row.details);
            let details: serde_json::Value = serde_json::from_str(&row.details).unwrap();
            assert_eq!(
                details["invitations_voided"], 1,
                "the pending invitation to the absorbed address is counted"
            );
        }
    })
    .await;
}

#[tokio::test]
async fn merge_rules() {
    bounded(async {
        let rig = Rig::new("domains_merge_rules").await;
        let (a, team) = (rig.fx.org, rig.fx.team);
        let b = rig.org("beta").await;
        let team_b = rig.fx.h.team(b, "core").await;
        let (_, admin_a) = rig.org_admin(a).await;
        let (_, admin_b) = rig.org_admin(b).await;
        let forbidden = DomainsError::Forbidden;

        let same = rig.pair(a, team).await;
        assert_eq!(
            rig.links
                .merge(&admin_a, same.from, same.from)
                .await
                .unwrap_err(),
            DomainsError::Merge(MergeError::SameUser)
        );

        let platform = rig.pair(a, team).await;
        rig.platform_role(platform.from, "platform_viewer").await;
        for (from, into) in [
            (platform.from, platform.into),
            (platform.into, platform.from),
        ] {
            assert_eq!(
                rig.links.merge(&admin_a, from, into).await.unwrap_err(),
                forbidden,
                "an organization admin never merges a user holding a platform role"
            );
            assert_eq!(
                rig.links.merge(rig.root(), from, into).await.unwrap_err(),
                DomainsError::Merge(MergeError::PlatformRole)
            );
        }
        assert!(rig.alive(&platform.s_from).await && rig.alive(&platform.s_into).await);
        assert_eq!(rig.status(platform.into).await, "active");

        let other = rig.user("beta-user@example.test", Some(b)).await;
        rig.member(other, b, Some(team_b), "member").await;
        let home = rig.pair(a, team).await;
        for admin in [&admin_a, &admin_b] {
            assert_eq!(
                rig.links.merge(admin, home.from, other).await.unwrap_err(),
                forbidden
            );
        }
        assert_eq!(
            rig.links
                .merge(rig.root(), home.from, other)
                .await
                .unwrap_err(),
            DomainsError::Merge(MergeError::CrossOrg)
        );

        let spread = rig.pair(a, team).await;
        rig.member(spread.from, b, Some(team_b), "member").await;
        assert_eq!(
            rig.links
                .merge(&admin_a, spread.from, spread.into)
                .await
                .unwrap_err(),
            forbidden,
            "a user with roles in another organization is out of an org admin's reach"
        );
        assert_eq!(
            rig.links
                .merge(rig.root(), spread.from, spread.into)
                .await
                .unwrap_err(),
            DomainsError::Merge(MergeError::CrossOrg)
        );

        let plain = rig.pair(a, team).await;
        let member = session(plain.from, at(Role::Member, RoleScope::Team(team)));
        assert_eq!(
            rig.links
                .merge(&member, home.from, home.into)
                .await
                .unwrap_err(),
            forbidden
        );
        assert_eq!(
            rig.links
                .merge(&admin_b, home.from, home.into)
                .await
                .unwrap_err(),
            forbidden
        );
        let ghost = UserId::new(Ulid::new());
        assert_eq!(
            rig.links
                .merge(&admin_a, home.from, ghost)
                .await
                .unwrap_err(),
            forbidden
        );
        assert_eq!(
            rig.links
                .merge(rig.root(), home.from, ghost)
                .await
                .unwrap_err(),
            DomainsError::NotFound
        );

        let inactive = rig.pair(a, team).await;
        rig.set_status(inactive.into, "disabled").await;
        assert_eq!(
            rig.links
                .merge(rig.root(), inactive.from, inactive.into)
                .await
                .unwrap_err(),
            DomainsError::Merge(MergeError::Inactive)
        );
        for pair in [&platform, &home, &spread, &inactive] {
            assert_eq!(rig.status(pair.from).await, "active");
            assert_eq!(
                rig.memberships_of(pair.from).await.len(),
                1 + usize::from(pair.from == spread.from)
            );
        }

        let done = rig
            .links
            .merge(&admin_a, plain.from, plain.into)
            .await
            .unwrap();
        assert_eq!(done.memberships_dropped, 1);
        assert_eq!(rig.status(plain.from).await, "disabled");
        assert_eq!(
            rig.links
                .merge(&admin_a, plain.from, plain.into)
                .await
                .unwrap_err(),
            forbidden,
            "the absorbed user holds no role in the organization any more"
        );
        assert_eq!(
            rig.links
                .merge(rig.root(), plain.from, plain.into)
                .await
                .unwrap_err(),
            DomainsError::Merge(MergeError::Inactive),
            "an absorbed user cannot be merged again"
        );
    })
    .await;
}

#[tokio::test]
async fn merge_releases_only_the_license_units_that_became_redundant() {
    bounded(async {
        let rig = Rig::new("domains_merge_units").await;
        let (a, team) = (rig.fx.org, rig.fx.team);
        let provider = rig.provider(Some(a)).await;
        let cases = [
            (true, true, 9, 3),
            (true, false, 9, 4),
            (false, true, 9, 4),
            (false, false, 9, 4),
        ];
        for (from_controlled, into_controlled, users, idp) in cases {
            let pair = rig.pair(a, team).await;
            if from_controlled {
                rig.link(pair.from, provider, "scim").await;
            }
            if into_controlled {
                rig.link(pair.into, provider, "jwt").await;
            }
            rig.set_usage("users", 10).await;
            rig.set_usage("idp_users", 4).await;
            rig.links
                .merge(rig.root(), pair.from, pair.into)
                .await
                .unwrap();
            assert_eq!(
                (rig.usage("users").await, rig.usage("idp_users").await),
                (users, idp),
                "from controlled {from_controlled}, into controlled {into_controlled}"
            );
        }
        let pair = rig.pair(a, team).await;
        rig.link(pair.from, provider, "scim").await;
        rig.link(pair.into, provider, "scim").await;
        rig.set_usage("users", 0).await;
        rig.set_usage("idp_users", 0).await;
        rig.links
            .merge(rig.root(), pair.from, pair.into)
            .await
            .unwrap();
        assert_eq!(
            (rig.usage("users").await, rig.usage("idp_users").await),
            (0, 0)
        );
    })
    .await;
}

#[tokio::test]
async fn unlink_invalidates_sessions() {
    bounded(async {
        let rig = Rig::new("domains_unlink").await;
        let (a, team) = (rig.fx.org, rig.fx.team);
        let b = rig.org("beta").await;
        let (_, admin_a) = rig.org_admin(a).await;
        let (_, admin_b) = rig.org_admin(b).await;
        let (pa, pp) = (rig.provider(Some(a)).await, rig.provider(None).await);
        let user = rig.user("linked@example.test", Some(a)).await;
        rig.member(user, a, Some(team), "member").await;
        let session_user = rig.issue(user).await;
        let link = rig.link(user, pa, "org_idp").await;
        let platform_link = rig.link(user, pp, "platform_oidc").await;
        rig.set_usage("idp_users", 3).await;
        let epoch = rig.epoch(user).await;

        let own = session(user, vec![]);
        for (actor, id) in [(&admin_b, link), (&own, link), (&admin_a, platform_link)] {
            assert_eq!(
                rig.links.unlink(actor, id).await.unwrap_err(),
                DomainsError::Forbidden
            );
        }
        assert!(rig.alive(&session_user).await);
        assert_eq!(rig.identities_of(user).await, 2);

        rig.links.unlink(&admin_a, link).await.unwrap();

        assert!(
            !rig.alive(&session_user).await,
            "the old session is invalid"
        );
        assert_eq!(rig.epoch(user).await, epoch + 1);
        assert_eq!(rig.identities_of(user).await, 1);
        assert_eq!(rig.usage("idp_users").await, 2);
        assert_eq!(rig.audits("identity.unlink").await, 1);
        assert_eq!(
            rig.links.unlink(&admin_a, link).await.unwrap_err(),
            DomainsError::Forbidden
        );
        assert_eq!(
            rig.links.unlink(rig.root(), link).await.unwrap_err(),
            DomainsError::NotFound
        );

        rig.links.unlink(rig.root(), platform_link).await.unwrap();
        assert_eq!(
            rig.usage("idp_users").await,
            2,
            "a platform link is not counted"
        );
    })
    .await;
}

#[tokio::test]
async fn unlink_counts_idp_users_without_underflow() {
    bounded(async {
        let rig = Rig::new("domains_unlink_units").await;
        let (a, team) = (rig.fx.org, rig.fx.team);
        let provider = rig.provider(Some(a)).await;

        let two = rig.user("two@example.test", Some(a)).await;
        rig.member(two, a, Some(team), "member").await;
        let (first, second) = (
            rig.link(two, provider, "scim").await,
            rig.link(two, provider, "saml").await,
        );
        rig.set_usage("idp_users", 1).await;
        rig.links.unlink(rig.root(), first).await.unwrap();
        assert_eq!(
            rig.usage("idp_users").await,
            1,
            "another controlled link remains"
        );
        rig.links.unlink(rig.root(), second).await.unwrap();
        assert_eq!(rig.usage("idp_users").await, 0);

        let zero = rig.user("zero@example.test", Some(a)).await;
        let link = rig.link(zero, provider, "jwt").await;
        rig.set_usage("idp_users", 0).await;
        rig.links.unlink(rig.root(), link).await.unwrap();
        assert_eq!(
            rig.usage("idp_users").await,
            0,
            "the counter never goes below zero"
        );

        let off = rig.user("off@example.test", Some(a)).await;
        let link = rig.link(off, provider, "scim").await;
        rig.set_status(off, "disabled").await;
        rig.set_usage("idp_users", 5).await;
        rig.links.unlink(rig.root(), link).await.unwrap();
        assert_eq!(
            rig.usage("idp_users").await,
            5,
            "a disabled user was not counted"
        );
    })
    .await;
}

#[tokio::test]
async fn unlink_of_a_user_with_roles_elsewhere_needs_a_platform_admin() {
    bounded(async {
        let rig = Rig::new("domains_unlink_reach").await;
        let (a, team) = (rig.fx.org, rig.fx.team);
        let b = rig.org("beta").await;
        let team_b = rig.fx.h.team(b, "core").await;
        let (_, admin_a) = rig.org_admin(a).await;
        let provider = rig.provider(Some(a)).await;
        let user = rig.user("spread@example.test", Some(a)).await;
        rig.member(user, a, Some(team), "member").await;
        rig.member(user, b, Some(team_b), "member").await;
        let link = rig.link(user, provider, "org_idp").await;
        let platform_user = rig.user("pv@example.test", Some(a)).await;
        rig.platform_role(platform_user, "platform_viewer").await;
        let platform_link = rig.link(platform_user, provider, "org_idp").await;

        for id in [link, platform_link] {
            assert_eq!(
                rig.links.unlink(&admin_a, id).await.unwrap_err(),
                DomainsError::Forbidden
            );
        }
        rig.links.unlink(rig.root(), link).await.unwrap();
        rig.links.unlink(rig.root(), platform_link).await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn identity_list_is_judged_per_row() {
    bounded(async {
        let rig = Rig::new("domains_link_list").await;
        let (a, team) = (rig.fx.org, rig.fx.team);
        let b = rig.org("beta").await;
        let (_, admin_a) = rig.org_admin(a).await;
        let (_, admin_b) = rig.org_admin(b).await;
        let (pa, pb, pp) = (
            rig.provider(Some(a)).await,
            rig.provider(Some(b)).await,
            rig.provider(None).await,
        );
        let plain = rig.user("plain@example.test", Some(a)).await;
        rig.member(plain, a, Some(team), "member").await;
        let viewer = rig.user("viewer@example.test", Some(a)).await;
        rig.platform_role(viewer, "platform_viewer").await;
        let spread = rig.user("spread@example.test", Some(a)).await;
        rig.member(spread, a, Some(team), "member").await;
        rig.member(spread, b, None, "org_admin").await;
        let (l_plain, l_platform, l_viewer, l_spread, l_other) = (
            rig.link(plain, pa, "org_idp").await,
            rig.link(plain, pp, "platform_oidc").await,
            rig.link(viewer, pa, "org_idp").await,
            rig.link(spread, pa, "org_idp").await,
            rig.link(plain, pb, "org_idp").await,
        );
        let ids = |rows: Vec<litellm_ports::identity::UserIdentityRow>| {
            let mut ids: Vec<_> = rows.into_iter().map(|r| r.id).collect();
            ids.sort();
            ids
        };
        let sorted = |mut ids: Vec<UserIdentityId>| {
            ids.sort();
            ids
        };

        let own = session(plain, vec![]);
        assert_eq!(
            ids(rig.links.list(&own, Some(plain), None).await.unwrap()),
            sorted(vec![l_plain, l_platform, l_other])
        );
        let stranger = session(UserId::new(Ulid::new()), vec![]);
        assert_eq!(
            ids(rig.links.list(&stranger, Some(plain), None).await.unwrap()),
            vec![]
        );
        assert_eq!(
            ids(rig.links.list(&admin_a, None, Some(a)).await.unwrap()),
            sorted(vec![l_plain, l_spread]),
            "no platform-role owner, no link of another organization's provider"
        );
        assert_eq!(
            ids(rig.links.list(&admin_b, None, Some(a)).await.unwrap()),
            vec![]
        );
        assert_eq!(
            rig.links.list(&admin_a, None, None).await.unwrap_err(),
            DomainsError::Forbidden
        );
        assert_eq!(
            ids(rig.links.list(rig.root(), None, None).await.unwrap()),
            sorted(vec![l_plain, l_platform, l_viewer, l_spread, l_other])
        );
    })
    .await;
}

struct Scim {
    provider: IdentityProviderId,
    external: String,
    groups: [Ulid; 2],
    pending: Ulid,
    accepted: Ulid,
}

impl Rig {
    /// SCIM state of `from`: an external id, membership of two groups (`into` is in the second)
    /// and two invitations, one pending and one already accepted.
    async fn scim_setup(&self, provider: IdentityProviderId, from: UserId, into: UserId) -> Scim {
        let pool = &self.fx.h.pool;
        let scim = Scim {
            provider,
            external: format!("ext-{}", Ulid::new()),
            groups: [Ulid::new(), Ulid::new()],
            pending: Ulid::new(),
            accepted: Ulid::new(),
        };
        sqlx::query!(
            "UPDATE users SET managed_by_provider_id = $2 WHERE id = ANY($1)",
            &[to_uuid(from.ulid()), to_uuid(into.ulid())][..],
            to_uuid(provider.ulid())
        )
        .execute(pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO scim_external_ids (provider_id, resource_type, external_id, resource_id)
             VALUES ($1, 'User', $2, $3)",
            to_uuid(provider.ulid()),
            scim.external,
            to_uuid(from.ulid())
        )
        .execute(pool)
        .await
        .unwrap();
        for group in scim.groups {
            sqlx::query!(
                "INSERT INTO scim_groups (id, provider_id, display_name) VALUES ($1, $2, $3)",
                to_uuid(group),
                to_uuid(provider.ulid()),
                format!("group-{group}")
            )
            .execute(pool)
            .await
            .unwrap();
        }
        for (group, user) in [
            (scim.groups[0], from),
            (scim.groups[1], from),
            (scim.groups[1], into),
        ] {
            sqlx::query!(
                "INSERT INTO scim_group_members (group_id, user_id) VALUES ($1, $2)",
                to_uuid(group),
                to_uuid(user.ulid())
            )
            .execute(pool)
            .await
            .unwrap();
        }
        for (id, accepted) in [(scim.pending, false), (scim.accepted, true)] {
            let token = id.to_string();
            sqlx::query!(
                "INSERT INTO invitations (id, org_id, team_id, email, role, token_sha256,
                                          expires_at, accepted_at, created_by)
                 VALUES ($1, $2, $3, (SELECT lower(email) FROM users WHERE id = $4), 'member',
                         sha256($5), now() + interval '1 day',
                         CASE WHEN $6 THEN now() END, 'test')",
                to_uuid(id),
                to_uuid(self.fx.org.ulid()),
                to_uuid(self.fx.team.ulid()),
                to_uuid(from.ulid()),
                token.as_bytes(),
                accepted
            )
            .execute(pool)
            .await
            .unwrap();
        }
        scim
    }

    async fn assert_scim_moved(&self, scim: &Scim, into: UserId) {
        let pool = &self.fx.h.pool;
        let owner = sqlx::query_scalar!(
            "SELECT resource_id FROM scim_external_ids
              WHERE provider_id = $1 AND resource_type = 'User' AND external_id = $2",
            to_uuid(scim.provider.ulid()),
            scim.external
        )
        .fetch_one(pool)
        .await
        .unwrap();
        assert_eq!(
            Ulid::from(owner),
            into.ulid(),
            "external id follows the survivor"
        );
        let groups: Vec<_> = scim.groups.iter().map(|g| to_uuid(*g)).collect();
        let members = sqlx::query!(
            "SELECT user_id FROM scim_group_members WHERE group_id = ANY($1)",
            &groups
        )
        .fetch_all(pool)
        .await
        .unwrap();
        assert_eq!(
            members.len(),
            2,
            "one row per group, none left on the source"
        );
        assert!(members.iter().all(|m| Ulid::from(m.user_id) == into.ulid()));
        let invitations = sqlx::query!(
            r#"SELECT id, (revoked_at IS NOT NULL) AS "revoked!" FROM invitations
                WHERE id = ANY($1) ORDER BY id"#,
            &[to_uuid(scim.pending), to_uuid(scim.accepted)][..]
        )
        .fetch_all(pool)
        .await
        .unwrap();
        for row in invitations {
            let pending = Ulid::from(row.id) == scim.pending;
            assert_eq!(
                row.revoked, pending,
                "only the pending invitation is voided"
            );
        }
    }

    /// Moves the claim's `created_at` and `last_checked_at` back by the given seconds.
    async fn age_claim(&self, id: EmailDomainClaimId, created: u64, checked: Option<u64>) {
        sqlx::query!(
            "UPDATE org_email_domains
                SET created_at = now() - $2::bigint * interval '1 second',
                    last_checked_at = now() - $3::bigint * interval '1 second'
              WHERE id = $1",
            to_uuid(id.ulid()),
            i64::try_from(created).unwrap(),
            checked.map(|c| i64::try_from(c).unwrap())
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
    }
}

#[test]
fn role_rank_orders_every_role_pair_explicitly() {
    let by_privilege = [
        Role::PlatformAdmin,
        Role::PlatformViewer,
        Role::OrgAdmin,
        Role::BillingAdmin,
        Role::TeamAdmin,
        Role::ProjectAdmin,
        Role::Member,
        Role::Viewer,
    ];
    for (i, higher) in by_privilege.iter().enumerate() {
        for (j, lower) in by_privilege.iter().enumerate() {
            assert_eq!(
                role_rank(*higher) < role_rank(*lower),
                i < j,
                "{higher:?} against {lower:?}"
            );
            assert_eq!(role_rank(*higher) == role_rank(*lower), i == j);
        }
    }
}

#[test]
fn claim_limits_table() {
    let ttl = PENDING_CLAIM_TTL;
    let interval = VERIFY_NOW_MIN_INTERVAL;
    for (pending, open) in [
        (0, true),
        (MAX_PENDING_CLAIMS_PER_ORG - 1, true),
        (MAX_PENDING_CLAIMS_PER_ORG, false),
        (MAX_PENDING_CLAIMS_PER_ORG + 1, false),
    ] {
        assert_eq!(may_open_claim(pending), open, "{pending} pending");
    }
    for (age, expired) in [
        (Duration::ZERO, false),
        (ttl - Duration::from_secs(1), false),
        (ttl, true),
        (ttl + Duration::from_secs(1), true),
    ] {
        assert_eq!(claim_expired(age), expired, "{age:?}");
    }
    for (since, due) in [
        (None, true),
        (Some(Duration::ZERO), false),
        (Some(interval - Duration::from_millis(1)), false),
        (Some(interval), true),
        (Some(interval * 2), true),
    ] {
        assert_eq!(verify_now_due(since), due, "{since:?}");
    }
}

#[tokio::test]
async fn pending_claims_are_capped_per_org() {
    bounded(async {
        let rig = Rig::new("domains_cap").await;
        let (a, b) = (rig.fx.org, rig.org("beta").await);
        let (_, admin_a) = rig.org_admin(a).await;
        let (_, admin_b) = rig.org_admin(b).await;
        let mut first = None;
        for i in 0..MAX_PENDING_CLAIMS_PER_ORG {
            let info = rig
                .domains
                .claim(&admin_a, a, &format!("cap-{i}.example"))
                .await
                .unwrap();
            first.get_or_insert(info.id);
        }
        assert_eq!(
            rig.domains
                .claim(&admin_a, a, "one-too-many.example")
                .await
                .unwrap_err(),
            DomainsError::TooManyPending
        );
        rig.domains
            .claim(&admin_b, b, "other-org.example")
            .await
            .unwrap();

        let first = first.unwrap();
        rig.domains.approve(rig.root(), first).await.unwrap();
        rig.domains
            .claim(&admin_a, a, "after-approval.example")
            .await
            .unwrap();
        assert_eq!(
            rig.domains
                .claim(&admin_a, a, "full-again.example")
                .await
                .unwrap_err(),
            DomainsError::TooManyPending,
            "a verified claim stops counting, a new pending one counts"
        );
    })
    .await;
}

#[tokio::test]
async fn stale_pending_claims_expire_in_the_verify_task() {
    bounded(async {
        let rig = Rig::new("domains_expiry").await;
        let b = rig.org("beta").await;
        let (stale, stale_value) = rig.claim("stale.example").await;
        let (fresh, _) = rig.claim("fresh.example").await;
        let (old_verified, _) = rig.claim("old-verified.example").await;
        rig.domains.approve(rig.root(), old_verified).await.unwrap();
        let past_ttl = PENDING_CLAIM_TTL.as_secs() + 3600;
        rig.age_claim(stale, past_ttl, None).await;
        rig.age_claim(old_verified, past_ttl, None).await;
        rig.dns
            .set("stale.example", Answer::Records(vec![stale_value]));

        let lease = rig.elect(1, 1).await;
        rig.job.run_once(&lease).await.unwrap();

        assert_eq!(
            rig.claim_state(stale).await.0,
            "revoked",
            "expired before it was checked"
        );
        assert_eq!(rig.claim_state(fresh).await.0, "pending");
        assert_eq!(rig.claim_state(old_verified).await.0, "verified");
        assert_eq!(rig.audits("email_domain.expire").await, 1);
        let (_, admin_b) = rig.org_admin(b).await;
        rig.domains
            .claim(&admin_b, b, "stale.example")
            .await
            .unwrap();

        let deposed = rig.elect(1, 2).await;
        rig.age_claim(fresh, past_ttl, None).await;
        assert!(matches!(
            rig.job.run_once(&deposed).await.unwrap_err(),
            JobError::Fenced { .. }
        ));
        assert_eq!(
            rig.claim_state(fresh).await.0,
            "pending",
            "a deposed leader expires nothing"
        );
    })
    .await;
}

#[tokio::test]
async fn verify_now_has_a_minimum_interval() {
    bounded(async {
        let rig = Rig::new("domains_interval").await;
        let a = rig.fx.org;
        let (_, admin_a) = rig.org_admin(a).await;
        let info = rig
            .domains
            .claim(&admin_a, a, "interval.example")
            .await
            .unwrap();

        assert_eq!(
            rig.domains.verify_now(&admin_a, info.id).await.unwrap(),
            VerifyOutcome::Unverified
        );
        assert_eq!(
            rig.domains.verify_now(&admin_a, info.id).await.unwrap_err(),
            DomainsError::TooSoon
        );
        let wait = VERIFY_NOW_MIN_INTERVAL.as_secs();
        rig.age_claim(info.id, 60, Some(wait - 5)).await;
        assert_eq!(
            rig.domains.verify_now(&admin_a, info.id).await.unwrap_err(),
            DomainsError::TooSoon
        );
        rig.age_claim(info.id, 60, Some(wait + 1)).await;
        rig.dns.set(
            "interval.example",
            Answer::Records(vec![info.txt_value.expose().to_owned()]),
        );
        assert_eq!(
            rig.domains.verify_now(&admin_a, info.id).await.unwrap(),
            VerifyOutcome::Verified
        );
    })
    .await;
}

#[tokio::test]
async fn verify_now_reports_verified_when_a_concurrent_check_won() {
    bounded(async {
        let rig = Rig::new("domains_verify_race").await;
        let a = rig.fx.org;
        let (_, admin_a) = rig.org_admin(a).await;
        let info = rig
            .domains
            .claim(&admin_a, a, "race-verify.example")
            .await
            .unwrap();
        let (entered, release) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
        rig.dns.set(
            "race-verify.example",
            Answer::Gate {
                entered: Arc::clone(&entered),
                release: Arc::clone(&release),
                records: vec![info.txt_value.expose().to_owned()],
            },
        );

        let (outcome, ()) = tokio::join!(rig.domains.verify_now(&admin_a, info.id), async {
            entered.notified().await;
            rig.domains.approve(rig.root(), info.id).await.unwrap();
            release.notify_one();
        });

        assert_eq!(outcome.unwrap(), VerifyOutcome::Verified);
    })
    .await;
}

#[tokio::test]
async fn unlinking_the_only_login_method_keeps_the_account_but_blocks_jit() {
    bounded(async {
        let rig = Rig::new("domains_only_link").await;
        let (a, team) = (rig.fx.org, rig.fx.team);
        let provider = rig.provider(None).await;
        let user = rig.user("only-link@example.test", Some(a)).await;
        rig.member(user, a, Some(team), "member").await;
        let link = rig.link(user, provider, "platform_oidc").await;

        rig.links.unlink(rig.root(), link).await.unwrap();

        assert_eq!(rig.status(user).await, "active");
        assert_eq!(rig.identities_of(user).await, 0);
        let plan = AppliedPlan {
            plan: LoginPlan::JitPlatform,
            provider,
            subject: "returning-subject".to_owned(),
            channel: IdentityChannel::PlatformOidc,
            email: Some("only-link@example.test".to_owned()),
            display_name: None,
            diff: RoleDiff::default(),
            limit: None,
            ids: LoginIds {
                user: UserId::new(Ulid::new()),
                identity: UserIdentityId::new(Ulid::new()),
                invitation_membership: MembershipId::new(Ulid::new()),
                memberships: Vec::new(),
                sync_audit: EventId::new(Ulid::new()),
                alert: EventId::new(Ulid::new()),
            },
        };
        let audit = AuditEntry {
            id: EventId::new(Ulid::new()),
            actor_kind: AuditActorKind::System,
            actor_id: "test".to_owned(),
        };
        assert_eq!(
            rig.logins.apply_login(&audit, &plan).await.unwrap_err(),
            LoginRepoError::EmailInUse
        );
        assert_eq!(rig.identities_of(user).await, 0);
    })
    .await;
}

#[tokio::test]
async fn merge_moves_foreign_idp_links_only_for_a_platform_admin() {
    bounded(async {
        let rig = Rig::new("domains_merge_foreign").await;
        let (a, team) = (rig.fx.org, rig.fx.team);
        let b = rig.org("beta").await;
        let team_b = rig.fx.h.team(b, "core").await;
        let (_, admin_a) = rig.org_admin(a).await;
        let (own, platform, foreign) = (
            rig.provider(Some(a)).await,
            rig.provider(None).await,
            rig.provider(Some(b)).await,
        );

        for (name, provider) in [("platform", platform), ("other org", foreign)] {
            let pair = rig.pair(a, team).await;
            rig.link(pair.from, own, "org_idp").await;
            rig.link(pair.from, provider, "scim").await;
            assert_eq!(
                rig.links
                    .merge(&admin_a, pair.from, pair.into)
                    .await
                    .unwrap_err(),
                DomainsError::Forbidden,
                "a link on the {name} IdP"
            );
            assert_eq!(rig.identities_of(pair.from).await, 2);
            assert_eq!(rig.status(pair.from).await, "active");
            let report = rig
                .links
                .merge(rig.root(), pair.from, pair.into)
                .await
                .unwrap();
            assert_eq!(report.identities, 2);
        }

        let clean = rig.pair(a, team).await;
        rig.link(clean.from, own, "org_idp").await;
        rig.links
            .merge(&admin_a, clean.from, clean.into)
            .await
            .unwrap();
        assert_eq!(rig.identities_of(clean.into).await, 1);

        let keyed = rig.pair(a, team).await;
        rig.key(b, team_b, keyed.from).await;
        assert_eq!(
            rig.links
                .merge(&admin_a, keyed.from, keyed.into)
                .await
                .unwrap_err(),
            DomainsError::Merge(MergeError::CrossOrg),
            "a key of another organization stops the merge"
        );
        assert_eq!(rig.status(keyed.from).await, "active");
    })
    .await;
}

#[tokio::test]
async fn verifying_a_verified_claim_answers_verified_and_a_revoked_one_is_gone() {
    bounded(async {
        let rig = Rig::new("domains_verify_settled_claims").await;
        let org = rig.fx.org;
        let (_, admin) = rig.org_admin(org).await;
        let approved = rig
            .domains
            .claim(&admin, org, "settled.example")
            .await
            .unwrap();
        rig.domains.approve(rig.root(), approved.id).await.unwrap();
        assert_eq!(
            rig.domains.verify_now(&admin, approved.id).await.unwrap(),
            VerifyOutcome::Verified
        );

        let dropped = rig
            .domains
            .claim(&admin, org, "dropped.example")
            .await
            .unwrap();
        rig.domains.revoke(rig.root(), dropped.id).await.unwrap();
        assert_eq!(
            rig.domains
                .verify_now(&admin, dropped.id)
                .await
                .unwrap_err(),
            DomainsError::NotFound
        );
    })
    .await;
}

#[tokio::test]
async fn the_domain_verify_task_declares_its_name_period_and_role() {
    bounded(async {
        let rig = Rig::new("domains_job_declaration").await;

        assert_eq!(rig.job.name(), JobName(JOB));
        assert_eq!(
            rig.job.schedule(),
            Schedule::Every(Duration::from_secs(600))
        );
        assert!(!rig.job.admin_only());
    })
    .await;
}

#[tokio::test]
async fn repository_failures_are_persistence_errors_and_leave_claims_unverified() {
    bounded(async {
        let rig = Rig::new("domains_repo_faults").await;
        let org = rig.fx.org;
        let (_, admin) = rig.org_admin(org).await;
        let switches = Arc::new(DomainSwitches::default());
        let flaky = || {
            FlakyDomain::new(
                PgDomainRepo::new(&rig.fx.h.pools, Arc::new(UlidGen)),
                Arc::clone(&switches),
            )
        };
        let domains = EmailDomains::new(flaky(), rig.dns.clone(), UlidGen);
        let job = DomainClaimVerify {
            repo: flaky(),
            resolver: rig.dns.clone(),
        };
        let due = VERIFY_NOW_MIN_INTERVAL.as_secs() + 1;
        let persistence = |error: DomainsError| matches!(error, DomainsError::Persistence(_));

        switches.claim_invalid.store(true, Ordering::SeqCst);
        assert_eq!(
            domains
                .claim(&admin, org, "fault.example")
                .await
                .unwrap_err(),
            DomainsError::InvalidDomain
        );
        switches.claim_invalid.store(false, Ordering::SeqCst);
        let info = domains.claim(&admin, org, "fault.example").await.unwrap();
        rig.dns.set(
            "fault.example",
            Answer::Records(vec![info.txt_value.expose().to_owned()]),
        );
        let (unmet, _) = rig.claim("unmet.example").await;

        switches.reserve_check.store(true, Ordering::SeqCst);
        assert!(persistence(
            domains.verify_now(&admin, info.id).await.unwrap_err()
        ));
        switches.reserve_check.store(false, Ordering::SeqCst);

        rig.age_claim(info.id, 60, Some(due)).await;
        switches.mark_verified.store(true, Ordering::SeqCst);
        assert!(persistence(
            domains.verify_now(&admin, info.id).await.unwrap_err()
        ));
        switches.mark_verified.store(false, Ordering::SeqCst);

        rig.age_claim(info.id, 60, Some(due)).await;
        switches
            .mark_verified_vanished
            .store(true, Ordering::SeqCst);
        assert_eq!(
            domains.verify_now(&admin, info.id).await.unwrap(),
            VerifyOutcome::Unverified,
            "a claim that vanished between the check and the write is not reported verified"
        );
        switches
            .mark_verified_vanished
            .store(false, Ordering::SeqCst);
        assert_eq!(rig.claim_state(info.id).await.0, "pending");

        let lease = rig.elect(1, 1).await;
        for broken in [
            &switches.expire_pending,
            &switches.pending,
            &switches.mark_verified,
        ] {
            broken.store(true, Ordering::SeqCst);
            assert!(job.run_once(&lease).await.is_err());
            broken.store(false, Ordering::SeqCst);
        }
        assert_eq!(rig.claim_state(info.id).await.0, "pending");

        switches.mark_checked.store(true, Ordering::SeqCst);
        assert!(job.run_once(&lease).await.is_err());
        assert_eq!(
            rig.claim_state(info.id).await.0,
            "verified",
            "one failed write does not stop the other claims from being verified"
        );
        switches.mark_checked.store(false, Ordering::SeqCst);

        job.run_once(&lease).await.unwrap();
        assert_eq!(rig.claim_state(unmet).await.0, "pending");
    })
    .await;
}

#[tokio::test]
async fn an_org_admin_cannot_withdraw_a_claim_that_was_verified_after_it_was_judged_pending() {
    bounded(async {
        let rig = Rig::new("domains_withdraw_race").await;
        let org = rig.fx.org;
        let (_, admin) = rig.org_admin(org).await;
        let switches = Arc::new(DomainSwitches::default());
        let domains = EmailDomains::new(
            FlakyDomain::new(
                PgDomainRepo::new(&rig.fx.h.pools, Arc::new(UlidGen)),
                Arc::clone(&switches),
            ),
            rig.dns.clone(),
            UlidGen,
        );
        let claim = domains.claim(&admin, org, "raced.example").await.unwrap();

        // The verification commits after the claim was read as pending and before the revoke.
        switches.verify_before_revoke.store(true, Ordering::SeqCst);
        assert_eq!(
            domains.revoke(&admin, claim.id).await.unwrap_err(),
            DomainsError::Forbidden,
            "the org admin's right was judged on a pending claim"
        );
        assert_eq!(rig.claim_state(claim.id).await.0, "verified");
        assert_eq!(rig.audits("email_domain.revoke").await, 0);
    })
    .await;
}
